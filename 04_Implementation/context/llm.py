"""TinyLlama context generation (llama.cpp backend, greedy decoding).

Determinism: the llama.cpp state is reset before every generation (prompt-cache reuse changes the
floating-point path and therefore greedy outputs), decoding is greedy (temperature 0, top_k 1), the seed,
thread count and batch size are fixed. Verified identical across calls and processes (implementation log).
There is NO template fallback: an empty or failed generation raises.
"""
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from pathlib import Path

SYSTEM_PROMPT = ("You are a configuration assistant for a home-network privacy defence that shapes IoT traffic "
                 "with padding, timing jitter and dummy packets. Rewrite the operator profile as ONE concise "
                 "sentence of operating guidance that states how much cover traffic may be spent and how "
                 "cautious the shaping must be. Do not add facts that are not in the profile.")


@dataclass(frozen=True)
class LLMConfig:
    model_path: str
    model_sha256: str
    n_ctx: int = 512
    n_threads: int = 4
    n_batch: int = 512
    seed: int = 0
    max_tokens: int = 64
    temperature: float = 0.0
    top_k: int = 1

    def generation_id(self) -> dict:
        return {"model_sha256": self.model_sha256, "n_ctx": self.n_ctx, "n_threads": self.n_threads,
                "n_batch": self.n_batch, "seed": self.seed, "max_tokens": self.max_tokens,
                "temperature": self.temperature, "top_k": self.top_k, "system_prompt": SYSTEM_PROMPT}


@dataclass(frozen=True)
class Generation:
    text: str
    seconds: float
    prompt_tokens: int
    completion_tokens: int
    finish_reason: str


def file_sha256(path: str | Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def messages_for(profile_text: str) -> list[dict]:
    return [{"role": "system", "content": SYSTEM_PROMPT}, {"role": "user", "content": profile_text}]


class TinyLlamaGenerator:
    """Real TinyLlama 1.1B Chat inference via llama-cpp-python."""

    def __init__(self, cfg: LLMConfig, verify_hash: bool = True):
        if verify_hash and file_sha256(cfg.model_path) != cfg.model_sha256:
            raise ValueError("TinyLlama model file does not match the recorded SHA-256")
        from llama_cpp import Llama
        t0 = time.perf_counter()
        self.llm = Llama(model_path=str(cfg.model_path), n_ctx=cfg.n_ctx, n_threads=cfg.n_threads,
                         n_batch=cfg.n_batch, seed=cfg.seed, verbose=False)
        self.load_seconds = time.perf_counter() - t0
        self.cfg = cfg

    def generate(self, profile_text: str) -> Generation:
        c = self.cfg
        self.llm.reset()
        t0 = time.perf_counter()
        o = self.llm.create_chat_completion(messages=messages_for(profile_text), temperature=c.temperature,
                                            top_k=c.top_k, max_tokens=c.max_tokens, seed=c.seed)
        dt = time.perf_counter() - t0
        text = " ".join(o["choices"][0]["message"]["content"].split())
        if not text:
            raise RuntimeError("TinyLlama returned an empty context description")
        u = o.get("usage", {})
        return Generation(text, dt, int(u.get("prompt_tokens", 0)), int(u.get("completion_tokens", 0)),
                          str(o["choices"][0].get("finish_reason")))
