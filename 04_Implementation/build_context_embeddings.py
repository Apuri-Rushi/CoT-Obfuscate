"""Build the cached LLM context table (D49) with REAL TinyLlama + MiniLM inference.

    .venv/Scripts/python.exe 04_Implementation/build_context_embeddings.py --run-id <id>

1. one operator profile per approved budget level (schema-validated; B_ref from training data only);
2. TinyLlama description (greedy, reset per call) -> cached;
3. determinism: every description regenerated ``determinism_repeats`` times (fresh state) and compared;
   embeddings re-encoded and compared;
4. latency: ``latency_repeats`` uncached generations / encodings per profile, timed separately;
5. writes ``<results_root>/<id>/context.json`` (descriptions, 384-d embeddings, timings, hashes) and the cache.
Nothing is overwritten.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import platform
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from context.encoder import EncoderConfig, MiniLMEncoder  # noqa: E402
from context.llm import LLMConfig, TinyLlamaGenerator  # noqa: E402
from context.pipeline import ContextCache, build_context  # noqa: E402
from context.schema import make_profile, render_profile  # noqa: E402

REPO = Path(__file__).resolve().parents[1]


def b_ref_from_training(ecfg: dict) -> float:
    from rl.data import load_setup
    base = yaml.safe_load((REPO / ecfg["base_config"]).read_text(encoding="utf-8"))
    return float(load_setup(base, REPO)["b_ref"])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--config", type=Path, default=REPO / "05_Experiments/configs/llm_context.yaml")
    a = ap.parse_args(argv)
    ecfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    c = ecfg["context"]
    rd = REPO / ecfg["output"]["results_root"] / a.run_id
    if (rd / "context.json").exists():
        raise FileExistsError(rd / "context.json")
    rd.mkdir(parents=True, exist_ok=True)

    t0 = time.perf_counter()
    b_ref = b_ref_from_training(ecfg)
    profiles = {lvl: make_profile(lvl, b_ref, c["budget_window_s"], c["max_added_latency_ms"], c["mechanisms"])
                for lvl in c["levels"]}
    L = c["llm"]
    lcfg = LLMConfig(model_path=str(REPO / L["model_path"]), model_sha256=L["model_sha256"], n_ctx=L["n_ctx"],
                     n_threads=L["n_threads"], n_batch=L["n_batch"], seed=L["seed"], max_tokens=L["max_tokens"],
                     temperature=L["temperature"], top_k=L["top_k"])
    E = c["encoder"]
    gen = TinyLlamaGenerator(lcfg)
    enc = MiniLMEncoder(EncoderConfig(model_dir=str(REPO / E["model_dir"]), revision=E["revision"],
                                      normalize=E["normalize"]))
    enc_id = {"repo": E["model_repo"], "revision": E["revision"], "normalize": E["normalize"]}
    ctx = build_context(profiles, gen, enc, lcfg.generation_id(), enc_id, ContextCache(rd / "context_cache.json"))

    # determinism and uncached latency (separately for generation and encoding)
    det, lat = {}, {}
    for lvl, p in profiles.items():
        txt = render_profile(p)
        regen = [gen.generate(txt) for _ in range(int(c["determinism_repeats"]))]
        reenc = [enc.encode(ctx[lvl]["description"]) for _ in range(int(c["determinism_repeats"]))]
        det[lvl] = {"descriptions_identical": all(g.text == ctx[lvl]["description"] for g in regen),
                    "embeddings_max_abs_diff": float(max(np.abs(v - np.asarray(ctx[lvl]["embedding"])).max()
                                                         for v, _ in reenc))}
        gs = [gen.generate(txt) for _ in range(int(c["latency_repeats"]))]
        es = [enc.encode(ctx[lvl]["description"])[1] for _ in range(int(c["latency_repeats"]))]
        lat[lvl] = {"generation_s": [g.seconds for g in gs], "completion_tokens": [g.completion_tokens for g in gs],
                    "encoding_s": es}
    emb = np.asarray([ctx[l]["embedding"] for l in profiles])
    sims = (emb @ emb.T).round(4).tolist()
    out = {"run_id": a.run_id, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
           "kind": "REAL model inference (TinyLlama GGUF via llama.cpp; MiniLM via sentence-transformers)",
           "b_ref_bytes_per_s": b_ref, "llm": {**L, "load_s": gen.load_seconds}, "encoder": {**E, "load_s": enc.load_seconds,
                                                                                            "dim": enc.dim},
           "platform": {"python": platform.python_version(), "machine": platform.machine(),
                        "processor": platform.processor()},
           "levels": c["levels"], "context": ctx, "determinism": det, "latency": lat,
           "embedding_cosine_similarity": {"order": list(profiles), "matrix": sims},
           "total_s": time.perf_counter() - t0}
    (rd / "context.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    for lvl in profiles:
        print(f"[{lvl}] {ctx[lvl]['description']}")
        print(f"   gen {np.mean(lat[lvl]['generation_s']):.2f}s  enc {np.mean(lat[lvl]['encoding_s'])*1000:.1f}ms  "
              f"det {det[lvl]}")
    print("cosine:", sims, f"dim {enc.dim}", f"-> {rd / 'context.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
