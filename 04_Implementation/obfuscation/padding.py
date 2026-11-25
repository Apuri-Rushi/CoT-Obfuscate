"""Packet padding requests (decision D28).

Policies
    uniform  pad_i ~ UniformInteger{0, ..., max_bytes}
    block    pad_i = ceil(size_i / block_bytes) * block_bytes - size_i   (deterministic)

Only packets whose direction is in ``directions`` (default outbound only) are padded. The
returned values are *requests*: TrafficReplay applies the packet-size cap (1,514 B, D17b), so a
block-padded packet whose target exceeds the cap is clipped to the cap and is then not a
multiple of the block size; a packet already above the cap is never shrunk. The actual added
bytes are what TrafficReplay records, not these requests.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class PaddingConfig:
    policy: str                      # "uniform" | "block"
    max_bytes: int | None = None     # P, for uniform
    block_bytes: int | None = None   # B, for block
    directions: tuple[int, ...] = (1,)

    def __post_init__(self) -> None:
        if self.policy == "uniform":
            if self.max_bytes is None or int(self.max_bytes) < 0:
                raise ValueError("uniform padding needs max_bytes >= 0")
        elif self.policy == "block":
            if self.block_bytes is None or int(self.block_bytes) <= 0:
                raise ValueError("block padding needs block_bytes > 0")
        else:
            raise ValueError(f"unknown padding policy {self.policy!r}")
        if not self.directions or not set(self.directions) <= {1, -1}:
            raise ValueError("directions must be a non-empty subset of {+1, -1}")

    @classmethod
    def from_dict(cls, d: dict) -> "PaddingConfig":
        return cls(policy=d["policy"], max_bytes=d.get("max_bytes"),
                   block_bytes=d.get("block_bytes"),
                   directions=tuple(int(x) for x in d.get("directions", (1,))))


def padding_requests(sizes: np.ndarray, directions: np.ndarray, cfg: PaddingConfig,
                     rng: np.random.Generator) -> np.ndarray:
    """Requested padding (bytes, int64 >= 0) for every packet of a trace."""
    sizes = np.asarray(sizes, dtype="i8")
    eligible = np.isin(np.asarray(directions), cfg.directions)
    if cfg.policy == "uniform":
        # drawn for every packet so the stream does not depend on the direction filter
        pad = rng.integers(0, int(cfg.max_bytes) + 1, size=len(sizes), dtype="i8")
    else:
        b = int(cfg.block_bytes)
        pad = (-sizes) % b
    return np.where(eligible, pad, 0).astype("i8")
