"""CC-PPO context representations (Stage 0b): REAL TinyLlama paraphrases + MiniLM, PCA, distinguishability.

    .venv/Scripts/python.exe 04_Implementation/build_cc_context.py --run-id <stage0 id>

For each of the 9 profiles: 6 paraphrases (seeded sampling, llama.cpp state reset per call; 0-4 = training
augmentation, 5 = held-out paraphrase used only in evaluation). MiniLM 384-d embeddings; centred PCA (k = 8) fitted
on the 7 TRAINING profiles x paraphrases 0-4 only. Reports cosine similarities, nearest-centroid identification of
held-out paraphrases (384-d and PCA), a keyword faithfulness check, and generation / encoding latency.
Writes <results_root>/<id>/cc_context.json. Nothing is overwritten.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import re
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from context.encoder import EncoderConfig, MiniLMEncoder  # noqa: E402
from context.llm import LLMConfig, TinyLlamaGenerator  # noqa: E402
from context.profiles import PREFERENCES, all_profiles, numeric_static, render_cc_profile, structured_vector  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
SYSTEM = ("You describe an operator profile of a home-network privacy defence to a traffic-shaping agent. Reply "
          "with ONE short sentence of at most 20 words that states the bandwidth budget level and the operator "
          "preference. No other text.")
PREF_WORDS = {"privacy-first": ("privacy first", "privacy-first", "prioriti", "privacy is", "privacy over"),
              "balanced": ("balanc", "justif", "weigh", "trade"),
              "utility-first": ("utility", "sparing", "costly", "minimi", "conserv")}


def generate(gen: TinyLlamaGenerator, text: str, seed: int, temperature: float, top_k: int, max_tokens: int):
    gen.llm.reset()
    t0 = time.perf_counter()
    o = gen.llm.create_chat_completion(messages=[{"role": "system", "content": SYSTEM},
                                                 {"role": "user", "content": text}],
                                       temperature=temperature, top_k=top_k, max_tokens=max_tokens, seed=seed)
    txt = " ".join(o["choices"][0]["message"]["content"].split())
    if not txt:
        raise RuntimeError("empty TinyLlama output")
    return txt, time.perf_counter() - t0, str(o["choices"][0].get("finish_reason"))


def faithful(p, txt: str) -> dict:
    t = txt.lower()
    budget = p.budget_level in t or f"{int(round(p.budget_fraction * 100))}%" in t
    pref = any(w in t for w in PREF_WORDS[p.preference])
    other = [q for q in PREFERENCES if q != p.preference and any(w in t for w in PREF_WORDS[q])]
    return {"budget_mentioned": bool(budget), "preference_mentioned": bool(pref), "conflicting_preference": other}


def nearest_centroid(train: dict, test: dict) -> float:
    keys = list(train)
    C = np.stack([np.mean(train[k], axis=0) for k in keys])
    C /= np.linalg.norm(C, axis=1, keepdims=True)
    hit = []
    for k in keys:
        v = test[k] / np.linalg.norm(test[k])
        hit.append(keys[int(np.argmax(C @ v))] == k)
    return float(np.mean(hit))


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--run-id", required=True)
    ap.add_argument("--config", type=Path, default=REPO / "05_Experiments/configs/cc_ppo.yaml")
    ap.add_argument("--out-name", default="cc_context.json")
    a = ap.parse_args(argv)
    cfg = yaml.safe_load(a.config.read_text(encoding="utf-8"))
    lc = cfg["llm_context"]
    m6 = yaml.safe_load((REPO / lc["base"]).read_text(encoding="utf-8"))["context"]
    rd = REPO / cfg["output"]["results_root"] / a.run_id
    out_path = rd / a.out_name
    if out_path.exists():
        raise FileExistsError(out_path)
    rd.mkdir(parents=True, exist_ok=True)
    from rl.data import load_setup
    base = yaml.safe_load((REPO / cfg["base_config"]).read_text(encoding="utf-8"))
    b_ref = float(load_setup(base, REPO)["b_ref"])
    P = all_profiles(b_ref)
    L, E = m6["llm"], m6["encoder"]
    gen = TinyLlamaGenerator(LLMConfig(model_path=str(REPO / L["model_path"]), model_sha256=L["model_sha256"],
                                       n_ctx=L["n_ctx"], n_threads=L["n_threads"], n_batch=L["n_batch"]))
    enc = MiniLMEncoder(EncoderConfig(model_dir=str(REPO / E["model_dir"]), revision=E["revision"]))
    npar = int(lc["paraphrases"])
    rec, emb, det = {}, {}, {}
    for p in P:
        text = render_cc_profile(p)
        rows = []
        for s in range(npar):
            txt, g_s, fin = generate(gen, text, s, lc["temperature"], lc["top_k"], lc["max_tokens"])
            v, e_s = enc.encode(txt)
            rows.append({"paraphrase": s, "text": txt, "generation_s": g_s, "encoding_s": e_s, "finish_reason": fin,
                         "faithfulness": faithful(p, txt)})
            emb.setdefault(p.key, []).append(v)
        again, _, _ = generate(gen, text, 0, lc["temperature"], lc["top_k"], lc["max_tokens"])
        det[p.key] = again == rows[0]["text"]
        rec[p.key] = {"profile": p.as_dict(), "held_out_profile": p.held_out, "profile_text": text, "paraphrases": rows}
        print(f"[{p.key}] {rows[0]['text']}", flush=True)
    E384 = {k: np.stack(v) for k, v in emb.items()}
    train_keys = [p.key for p in P if not p.held_out]
    X = np.concatenate([E384[k][:5] for k in train_keys])
    mu = X.mean(axis=0)
    _, _, Vt = np.linalg.svd(X - mu, full_matrices=False)
    k = int(lc["pca_components"])
    W = Vt[:k]
    proj = {kk: (v - mu) @ W.T for kk, v in E384.items()}
    scale = float(np.std(np.concatenate([proj[kk][:5] for kk in train_keys])))
    proj = {kk: v / scale for kk, v in proj.items()}
    keys = [p.key for p in P]
    M = np.stack([E384[kk][:5].mean(axis=0) for kk in keys])
    M /= np.linalg.norm(M, axis=1, keepdims=True)
    pairs = [(E384[kk][i] @ E384[kk][j]) for kk in keys for i in range(5) for j in range(i + 1, 5)]
    fa = [r["faithfulness"] for kk in keys for r in rec[kk]["paraphrases"]]
    struct = {p.key: structured_vector(p).tolist() for p in P}
    numer = {p.key: numeric_static(p).tolist() for p in P}
    out = {"run_id": a.run_id, "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
           "kind": "REAL TinyLlama (llama.cpp) + MiniLM inference", "system_prompt": SYSTEM,
           "sampling": {"temperature": lc["temperature"], "top_k": lc["top_k"], "max_tokens": lc["max_tokens"],
                        "seeds": list(range(npar))},
           "b_ref_bytes_per_s": b_ref, "profiles": rec, "determinism_paraphrase0_regenerated_identical": det,
           "pca": {"k": k, "fitted_on": "training profiles x paraphrases 0-4", "mean": mu.tolist(),
                   "components": W.tolist(), "scale": scale,
                   "explained_variance_ratio": (np.linalg.svd(X - mu, compute_uv=False)[:k] ** 2 /
                                                (np.linalg.svd(X - mu, compute_uv=False) ** 2).sum()).tolist()},
           "llm_table_pca": {kk: v.tolist() for kk, v in proj.items()},
           "metrics": {
               "cosine_between_profile_means_384": {"order": keys, "matrix": (M @ M.T).round(4).tolist(),
                                                    "offdiag_min": float((M @ M.T)[~np.eye(9, dtype=bool)].min()),
                                                    "offdiag_max": float((M @ M.T)[~np.eye(9, dtype=bool)].max())},
               "cosine_within_profile_paraphrases_384": {"mean": float(np.mean(pairs)), "min": float(np.min(pairs))},
               "heldout_paraphrase_nearest_centroid_acc_384": nearest_centroid({kk: E384[kk][:5] for kk in keys},
                                                                               {kk: E384[kk][5] for kk in keys}),
               "heldout_paraphrase_nearest_centroid_acc_pca": nearest_centroid({kk: proj[kk][:5] for kk in keys},
                                                                               {kk: proj[kk][5] for kk in keys}),
               "chance_accuracy": 1 / 9,
               "structured_distinct_vectors": len({tuple(v) for v in struct.values()}),
               "numeric_distinct_vectors": len({tuple(v) for v in numer.values()}),
               "faithfulness": {"budget_mentioned": float(np.mean([f["budget_mentioned"] for f in fa])),
                                "preference_mentioned": float(np.mean([f["preference_mentioned"] for f in fa])),
                                "conflicting_preference": float(np.mean([bool(f["conflicting_preference"]) for f in fa])),
                                "n": len(fa)},
               "generation_s": {"mean": float(np.mean([r["generation_s"] for kk in keys for r in rec[kk]["paraphrases"]])),
                                "max": float(np.max([r["generation_s"] for kk in keys for r in rec[kk]["paraphrases"]]))},
               "encoding_s": {"mean": float(np.mean([r["encoding_s"] for kk in keys for r in rec[kk]["paraphrases"]])),
                              "max": float(np.max([r["encoding_s"] for kk in keys for r in rec[kk]["paraphrases"]]))},
               "truncated_share": float(np.mean([r["finish_reason"] == "length" for kk in keys
                                                 for r in rec[kk]["paraphrases"]]))}}
    out_path.write_text(json.dumps(out, indent=1), encoding="utf-8")
    print(json.dumps(out["metrics"], indent=1)[:3000])
    print("determinism:", det)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
