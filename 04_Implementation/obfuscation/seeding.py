"""Deterministic random generators keyed by (seed, capture, mechanism).

Each mechanism of each capture gets its own independent stream, derived with
``numpy.random.SeedSequence`` from the base seed and stable SHA-256 hashes of the keys. Results
therefore do not depend on the order in which captures or mechanisms are processed, and the
padding draws of a capture are identical in the padding-only and the combined condition
(same seed, same capture, same mechanism key, same parameters).
"""
from __future__ import annotations

import hashlib

import numpy as np


def _key_int(key: str) -> int:
    return int.from_bytes(hashlib.sha256(key.encode("utf-8")).digest()[:8], "little")


def generator(seed: int, *keys: str) -> np.random.Generator:
    if int(seed) < 0:
        raise ValueError("seed must be non-negative")
    return np.random.default_rng(np.random.SeedSequence([int(seed), *(_key_int(k) for k in keys)]))
