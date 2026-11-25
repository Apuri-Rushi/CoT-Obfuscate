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
    _i: int = field(default=0, init=False, repr=False)
    _last_emit: dict = field(default_factory=dict, init=False, repr=False)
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
        self.reset()

    @classmethod
    def from_config(cls, times, sizes, directions, cfg: dict) -> "TrafficReplay":
        """Build a replay using ``cfg["simulator"]`` (``max_packet_size``; absent = no cap)."""
        sim = cfg.get("simulator") or {}
        return cls(times, sizes, directions, max_packet_size=sim.get("max_packet_size"))

    # ------------------------------------------------------------------ state
    def reset(self) -> ReplayPacket | None:
        self._i = 0
        self._last_emit = {1: -np.inf, -1: -np.inf}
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
    def step(self, pad_bytes: int = 0, delay_s: float = 0.0,
             inject: list[tuple[int, int]] | None = None) -> list[ReplayPacket]:
        """Process the current original packet; return the packets emitted by this step."""
        if self.done:
            raise RuntimeError("replay finished; call reset()")
        if pad_bytes < 0 or delay_s < 0:
            raise ValueError("pad_bytes and delay_s must be non-negative")
        i = self._i
        t0, size, d = float(self.times[i]), int(self.sizes[i]), int(self.directions[i])
        out: list[ReplayPacket] = []

        for dsize, ddir in inject or ():
            if int(dsize) <= 0 or ddir not in (1, -1):
                raise ValueError("dummy packets need size > 0 and direction +1/-1")
            te = max(t0, self._last_emit[ddir])
            self._last_emit[ddir] = te
            out.append(ReplayPacket(te, int(dsize), int(ddir), True, -1))
            self.overhead.dummy_packets += 1
            self.overhead.dummy_bytes += int(dsize)

        new_size = size + int(pad_bytes)
        if self.max_packet_size is not None:
            new_size = min(new_size, max(size, self.max_packet_size))
        self.overhead.padding_bytes += new_size - size

        te = max(t0 + float(delay_s), self._last_emit[d])
        self._last_emit[d] = te
        added = te - t0
        self.overhead.total_delay_s += added
        self.overhead.max_delay_s = max(self.overhead.max_delay_s, added)
        out.append(ReplayPacket(te, new_size, d, False, i))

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
