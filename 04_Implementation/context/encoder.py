"""all-MiniLM-L6-v2 sentence embeddings (sentence-transformers, CPU, L2-normalised, 384 dimensions)."""
from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class EncoderConfig:
    model_dir: str
    revision: str
    normalize: bool = True


class MiniLMEncoder:
    def __init__(self, cfg: EncoderConfig):
        from sentence_transformers import SentenceTransformer
        t0 = time.perf_counter()
        self.model = SentenceTransformer(str(cfg.model_dir), device="cpu")
        self.load_seconds = time.perf_counter() - t0
        self.cfg = cfg
        self.dim = int(self.model.get_sentence_embedding_dimension())

    def encode(self, text: str) -> tuple[np.ndarray, float]:
        t0 = time.perf_counter()
        e = self.model.encode([text], normalize_embeddings=self.cfg.normalize, convert_to_numpy=True)[0]
        dt = time.perf_counter() - t0
        e = np.asarray(e, dtype=np.float32)
        if e.shape != (self.dim,) or not np.all(np.isfinite(e)):
            raise RuntimeError("invalid MiniLM embedding")
        return e, dt
