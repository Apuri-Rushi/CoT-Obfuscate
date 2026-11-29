"""Context pipeline: profile -> TinyLlama description -> MiniLM embedding, with a content-addressed cache.

Cache key of a description = sha256(generation settings incl. model hash + rendered profile); cache key of an
embedding = sha256(encoder revision + description). Cached entries record the measured latencies of the run
that produced them; a cache hit never invents a latency (``cached: true`` is recorded instead).
The generator / encoder are injected, so tests can use mocks (clearly separated from real-model results).
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .schema import OperatorProfile, render_profile


def _h(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


class ContextCache:
    def __init__(self, path: Path | None):
        self.path = Path(path) if path else None
        self.data = {"descriptions": {}, "embeddings": {}}
        if self.path and self.path.exists():
            self.data = json.loads(self.path.read_text(encoding="utf-8"))

    def save(self) -> None:
        if self.path:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps(self.data, indent=1), encoding="utf-8")


def build_context(profiles: dict[str, OperatorProfile], generator, encoder, gen_id: dict, enc_id: dict,
                  cache: ContextCache) -> dict:
    """Returns {key: {profile, profile_text, description, embedding (list), timings, cache flags}}."""
    out = {}
    for key, p in profiles.items():
        text_in = render_profile(p)
        dkey = _h({"gen": gen_id, "prompt": text_in})
        rec = {"profile": p.as_dict(), "profile_text": text_in, "description_key": dkey}
        if dkey in cache.data["descriptions"]:
            d = cache.data["descriptions"][dkey]
            rec.update(description=d["text"], generation=dict(d["generation"], cached=True))
        else:
            g = generator.generate(text_in)
            gen = {"seconds": g.seconds, "prompt_tokens": g.prompt_tokens, "completion_tokens": g.completion_tokens,
                   "finish_reason": g.finish_reason}
            cache.data["descriptions"][dkey] = {"text": g.text, "generation": gen}
            rec.update(description=g.text, generation=dict(gen, cached=False))
        ekey = _h({"enc": enc_id, "text": rec["description"]})
        rec["embedding_key"] = ekey
        if ekey in cache.data["embeddings"]:
            e = cache.data["embeddings"][ekey]
            rec.update(embedding=e["vector"], encoding=dict(e["encoding"], cached=True))
        else:
            v, s = encoder.encode(rec["description"])
            enc = {"seconds": s, "dim": int(len(v))}
            cache.data["embeddings"][ekey] = {"vector": [float(x) for x in v], "encoding": enc}
            rec.update(embedding=[float(x) for x in v], encoding=dict(enc, cached=False))
        out[key] = rec
    cache.save()
    return out


def embedding_table(ctx: dict, order: list[str]) -> np.ndarray:
    return np.asarray([ctx[k]["embedding"] for k in order], dtype=np.float32)
