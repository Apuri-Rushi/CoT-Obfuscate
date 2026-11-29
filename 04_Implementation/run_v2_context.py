"""LLM-CC-PPO v2, Stages 1-2: grounded context generation, validation, fallback, representation and E7 evaluation.

    .venv/Scripts/python.exe 04_Implementation/run_v2_context.py --phase pilot    --run-id <id>
    .venv/Scripts/python.exe 04_Implementation/run_v2_context.py --phase generate --run-id <id>
    .venv/Scripts/python.exe 04_Implementation/run_v2_context.py --phase analyse  --run-id <id>

pilot    : grounded prompt on the 7 TRAINING profiles with development seeds only (never used for any metric); used
           to freeze the prompt before the pre-registered generation.
generate : REAL TinyLlama inference, all offline and cached (never inside the PPO decision loop):
           grounded greedy + seeded samples 0-14 for the 9 profiles; regeneration checks; the CC-PPO (E1) prompt
           re-run for seed 5 (must reproduce the archive) and seeds 6-14; E7 extraction of the author-written
           benchmark statements. Writes generations.json only (no validation is printed, so that the author labels
           are written before the validator results are seen).
analyse  : validator + fallback + audit log, corruption suite, author-labelled detection metrics, MiniLM
           representations of every arm (E1, E2, E3, E4, E4-T, E6), gates, E7 metrics, context tables for PPO.
No traffic data (training, validation or test) are loaded by this script.
"""
from __future__ import annotations

import argparse
import csv
import ctypes
import datetime as dt
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import numpy as np  # noqa: E402
import yaml  # noqa: E402

from context.corruptions import TYPES, corrupt, valid_variants  # noqa: E402
from context.grounded import (accept_or_fallback, canonical_text, extract_messages, grounded_messages,  # noqa: E402
                              grounded_prompt, rule_baseline, sha, slot_prefill, validate_context,
                              validate_extraction)
from context.profiles import LEVELS, PREFERENCES, all_profiles, render_cc_profile, structured_vector  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
CFG = REPO / "05_Experiments/configs/llm_cc_ppo_v2.yaml"


def peak_rss_mb() -> float | None:
    if os.name != "nt":
        return None

    class PMC(ctypes.Structure):
        _fields_ = [("cb", ctypes.c_ulong), ("PageFaultCount", ctypes.c_ulong),
                    ("PeakWorkingSetSize", ctypes.c_size_t), ("WorkingSetSize", ctypes.c_size_t),
                    ("QuotaPeakPagedPoolUsage", ctypes.c_size_t), ("QuotaPagedPoolUsage", ctypes.c_size_t),
                    ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t), ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
                    ("PagefileUsage", ctypes.c_size_t), ("PeakPagefileUsage", ctypes.c_size_t)]
    c = PMC()
    c.cb = ctypes.sizeof(PMC)
    k32, psapi = ctypes.windll.kernel32, ctypes.windll.psapi
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    psapi.GetProcessMemoryInfo.argtypes = [ctypes.c_void_p, ctypes.POINTER(PMC), ctypes.c_ulong]
    if not psapi.GetProcessMemoryInfo(k32.GetCurrentProcess(), ctypes.byref(c), c.cb):
        return None
    return c.PeakWorkingSetSize / 2**20


def file_sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def git_state() -> dict:
    run = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    return {"commit": run("rev-parse", "HEAD"), "branch": run("branch", "--show-current"), "dirty": bool(run("status", "--porcelain"))}


def jdump(path: Path, obj) -> None:
    if path.exists():
        raise FileExistsError(path)
    path.write_text(json.dumps(obj, indent=1), encoding="utf-8")


def load_cfg() -> dict:
    return yaml.safe_load(CFG.read_text(encoding="utf-8"))


def archived(cfg) -> dict:
    p = REPO / "05_Experiments/results/cc_ppo" / cfg["stage0_run"] / cfg["archived_context"]
    return json.loads(p.read_text(encoding="utf-8"))


def profiles(cfg):
    return all_profiles(float(archived(cfg)["b_ref_bytes_per_s"]))


# ----------------------------------------------------------------------------------------------- generation
class Gen:
    def __init__(self, cfg):
        from context.llm import LLMConfig, TinyLlamaGenerator
        m6 = yaml.safe_load((REPO / cfg["llm_base_config"]).read_text(encoding="utf-8"))["context"]["llm"]
        self.cfg_llm = m6
        g = TinyLlamaGenerator(LLMConfig(model_path=str(REPO / m6["model_path"]), model_sha256=m6["model_sha256"],
                                         n_ctx=m6["n_ctx"], n_threads=m6["n_threads"], n_batch=m6["n_batch"]))
        self.llm, self.load_s = g.llm, g.load_seconds

    def __call__(self, messages, *, seed, temperature, top_k, max_tokens) -> dict:
        self.llm.reset()
        t0 = time.perf_counter()
        o = self.llm.create_chat_completion(messages=messages, temperature=temperature, top_k=top_k,
                                            max_tokens=max_tokens, seed=seed)
        g = time.perf_counter() - t0
        u = o.get("usage", {})
        return {"text": " ".join(o["choices"][0]["message"]["content"].split()), "generation_s": g,
                "finish_reason": str(o["choices"][0].get("finish_reason")),
                "prompt_tokens": int(u.get("prompt_tokens", 0)), "completion_tokens": int(u.get("completion_tokens", 0))}

    def grounded(self, p, *, seed, temperature, top_k, max_tokens) -> dict:
        """Slot-prefilled grounded generation; the returned text is prefill + completion (one line)."""
        self.llm.reset()
        t0 = time.perf_counter()
        o = self.llm.create_completion(grounded_prompt(p), temperature=temperature, top_k=top_k,
                                       max_tokens=max_tokens, seed=seed, stop=["</s>", "<|"])
        g = time.perf_counter() - t0
        u = o.get("usage", {})
        lines = [ln.strip() for ln in o["choices"][0]["text"].split("\n") if ln.strip()]
        comp = " ".join(lines[0].split()) if lines else ""      # first non-empty line (one-line format)
        raw_finish = str(o["choices"][0].get("finish_reason"))
        # the kept line was cut by the token limit only if no later line was started
        line_finish = "length" if raw_finish == "length" and len(lines) <= 1 else "stop"
        return {"text": slot_prefill(p) + comp, "completion": comp, "generation_s": g,
                "finish_reason": line_finish, "raw_finish_reason": raw_finish, "raw_completion": o["choices"][0]["text"],
                "prompt_tokens": int(u.get("prompt_tokens", 0)), "completion_tokens": int(u.get("completion_tokens", 0))}


def phase_pilot(cfg, rd: Path) -> None:
    G = cfg["grounded"]
    gen = Gen(cfg)
    rows = []
    for p in [q for q in profiles(cfg) if not q.held_out]:
        for s in cfg["pilot"]["seeds"]:
            r = gen.grounded(p, seed=s, temperature=G["temperature"], top_k=G["top_k"], max_tokens=G["max_tokens"])
            rows.append({"profile": p.key, "seed": s, **r})
            print(f"[{p.key} s{s}] ({r['finish_reason']}) {r['text']}", flush=True)
    jdump(rd / "pilot.json", {"note": "development seeds on training profiles; not used for any metric", "rows": rows,
                              "grounded_module_sha256": file_sha(REPO / "04_Implementation/context/grounded.py")})


def phase_generate(cfg, rd: Path) -> None:
    from build_cc_context import SYSTEM as OLD_SYSTEM
    G, O, X = cfg["grounded"], cfg["old_prompt"], cfg["extract"]
    t_all = time.perf_counter()
    gen = Gen(cfg)
    P = profiles(cfg)
    out = {"git": git_state(), "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
           "config_sha256": file_sha(CFG), "preregistration_sha256": file_sha(REPO / cfg["preregistration"]),
           "grounded_module_sha256": file_sha(REPO / "04_Implementation/context/grounded.py"),
           "llm_load_s": gen.load_s, "grounded": [], "old_prompt": [], "e7": [], "determinism": {}}
    kw = dict(temperature=G["temperature"], top_k=G["top_k"], max_tokens=G["max_tokens"])
    for p in P:
        r = gen.grounded(p, seed=0, temperature=0.0, top_k=1, max_tokens=G["max_tokens"])
        out["grounded"].append({"profile": p.key, "seed": None, "decoding": "greedy", **r})
        for s in G["seeds"]:
            out["grounded"].append({"profile": p.key, "seed": s, "decoding": "sampled", **gen.grounded(p, seed=s, **kw)})
        again_g = gen.grounded(p, seed=0, temperature=0.0, top_k=1, max_tokens=G["max_tokens"])["text"]
        again_s = gen.grounded(p, seed=G["seeds"][0], **kw)["text"]
        first = {(r_["seed"]): r_["text"] for r_ in out["grounded"] if r_["profile"] == p.key}
        out["determinism"][p.key] = {"greedy_identical": again_g == first[None], "seed0_identical": again_s == first[G["seeds"][0]]}
        print(f"[grounded {p.key}] done", flush=True)
    arch = archived(cfg)["profiles"]
    for p in P:
        for s in O["seeds"]:
            r = gen([{"role": "system", "content": OLD_SYSTEM}, {"role": "user", "content": render_cc_profile(p)}],
                    seed=s, temperature=O["temperature"], top_k=O["top_k"], max_tokens=O["max_tokens"])
            rec = {"profile": p.key, "seed": s, **r}
            if s < len(arch[p.key]["paraphrases"]):
                rec["identical_to_archive"] = r["text"] == arch[p.key]["paraphrases"][s]["text"]
            out["old_prompt"].append(rec)
        print(f"[old prompt {p.key}] done", flush=True)
    bench = yaml.safe_load((REPO / cfg["e7"]["benchmark"]).read_text(encoding="utf-8"))
    for item in bench["statements"]:
        r = gen(extract_messages(item["text"]), seed=0, temperature=0.0, top_k=1, max_tokens=X["max_tokens"])
        out["e7"].append({"id": item["id"], **r})
    out["e7_benchmark_sha256"] = file_sha(REPO / cfg["e7"]["benchmark"])
    out["elapsed_s"] = time.perf_counter() - t_all
    out["peak_rss_mb"] = peak_rss_mb()
    jdump(rd / "generations.json", out)
    print(json.dumps({"elapsed_s": out["elapsed_s"], "peak_rss_mb": out["peak_rss_mb"], "determinism": out["determinism"],
                      "old_prompt_seed5_identical_to_archive": [r["identical_to_archive"] for r in out["old_prompt"]
                                                                if "identical_to_archive" in r]}, indent=1))


# ----------------------------------------------------------------------------------------------- metrics
def unit(v):
    v = np.asarray(v, "f8")
    return v / np.linalg.norm(v, axis=-1, keepdims=True)


def rep_metrics(E: dict, keys: list, train_seeds: list, held_seeds: list, train_profiles: list, held_profiles: list) -> dict:
    """E[key][seed] -> vector. Nearest-centroid (cosine) and logistic-probe metrics."""
    from sklearn.linear_model import LogisticRegression
    C = {k: unit(np.mean([E[k][s] for s in train_seeds], axis=0)) for k in keys}
    within = [float(unit(E[k][a]) @ unit(E[k][b])) for k in keys for i, a in enumerate(train_seeds) for b in train_seeds[i + 1:]]
    M = np.stack([C[k] for k in keys])
    B = M @ M.T
    off = B[~np.eye(len(keys), dtype=bool)]

    def nc(v):
        return keys[int(np.argmax(M @ unit(v)))]
    held = [nc(E[k][s]) == k for k in keys for s in held_seeds]
    lopo = []
    for k in keys:
        for s in train_seeds:
            Ck = {kk: unit(np.mean([E[kk][t] for t in train_seeds if not (kk == k and t == s)], axis=0)) for kk in keys}
            Mk = np.stack([Ck[kk] for kk in keys])
            lopo.append(keys[int(np.argmax(Mk @ unit(E[k][s])))] == k)
    Xtr = np.stack([E[k][s] for k in train_profiles for s in train_seeds]).astype("f8")
    probe = {}
    for name, idx in (("level", 0), ("preference", 1)):
        ytr = [k.split("/")[idx] for k in train_profiles for _ in train_seeds]
        res = {}
        if len(set(ytr)) > 1:
            clf = LogisticRegression(C=1.0, max_iter=5000).fit(Xtr, ytr)
            for split, ks in (("training_profiles_heldout_seeds", train_profiles), ("heldout_profiles_heldout_seeds", held_profiles)):
                Xte = np.stack([E[k][s] for k in ks for s in held_seeds]).astype("f8")
                yte = [k.split("/")[idx] for k in ks for _ in held_seeds]
                res[split] = {"accuracy": float(np.mean(clf.predict(Xte) == np.array(yte))), "n": len(yte)}
        probe[name] = res
    return {"within_profile_cosine": {"mean": float(np.mean(within)), "min": float(np.min(within)), "n_pairs": len(within)},
            "between_profile_cosine": {"mean": float(off.mean()), "min": float(off.min()), "max": float(off.max())},
            "heldout_seed_identification": {"accuracy": float(np.mean(held)), "correct": int(np.sum(held)), "n": len(held)},
            "leave_one_out_identification_training_seeds": {"accuracy": float(np.mean(lopo)), "n": len(lopo)},
            "linear_probe": probe, "dim": int(len(next(iter(next(iter(E.values())).values()))))}


def detection(results: list[bool], labels: list[bool]) -> dict:
    """results: rejected?; labels: has error? -> recall on erroneous, false rejection on error-free (with denominators)."""
    r, y = np.array(results), np.array(labels)
    n_err, n_ok = int(y.sum()), int((~y).sum())
    return {"n_erroneous": n_err, "detected": int((r & y).sum()), "recall": float((r & y).sum() / n_err) if n_err else None,
            "n_error_free": n_ok, "falsely_rejected": int((r & ~y).sum()),
            "false_rejection_rate": float((r & ~y).sum() / n_ok) if n_ok else None,
            "precision": float((r & y).sum() / r.sum()) if r.sum() else None}


def phase_analyse(cfg, rd: Path) -> None:
    from context.encoder import EncoderConfig, MiniLMEncoder
    t_all = time.perf_counter()
    gen = json.loads((rd / "generations.json").read_text(encoding="utf-8"))
    P = profiles(cfg)
    byk = {p.key: p for p in P}
    keys = [p.key for p in P]
    trk = [p.key for p in P if not p.held_out]
    hok = [p.key for p in P if p.held_out]
    G = cfg["grounded"]
    train_seeds, held_seeds = G["train_seeds"], G["heldout_metric_seeds"]
    labels_g = yaml.safe_load((REPO / cfg["labels"]["grounded"]).read_text(encoding="utf-8"))
    labels_a = yaml.safe_load((REPO / cfg["labels"]["archived"]).read_text(encoding="utf-8"))
    out = {"git": git_state(), "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(), "config_sha256": file_sha(CFG),
           "preregistration_sha256": file_sha(REPO / cfg["preregistration"]),
           "labels_sha256": {k: file_sha(REPO / v) for k, v in cfg["labels"].items()},
           "data_used": "no traffic data; TinyLlama outputs, author labels and the author-written E7 benchmark only"}

    # ---- 1. validation + fallback + audit log (grounded outputs)
    audit = []
    for r in gen["grounded"]:
        rec = accept_or_fallback(r["text"], byk[r["profile"]], r["finish_reason"])
        rec.update(seed=r["seed"], decoding=r["decoding"], generation_s=r["generation_s"],
                   prompt_sha256=sha(grounded_prompt(byk[r["profile"]])),
                   user_prompt=grounded_messages(byk[r["profile"]])[1]["content"], completion=r.get("completion"))
        audit.append(rec)
    sampled = [a for a in audit if a["decoding"] == "sampled"]
    cat_counts = {}
    for a in sampled:
        for c in a["categories"]:
            cat_counts[c] = cat_counts.get(c, 0) + 1
    out["reliability_grounded"] = {
        "n_sampled": len(sampled), "accepted_sampled": int(sum(a["accepted"] for a in sampled)),
        "fallback_rate_sampled": float(np.mean([a["fallback_used"] for a in sampled])),
        "fallback_rate_train_seeds": float(np.mean([a["fallback_used"] for a in sampled if a["seed"] in train_seeds])),
        "fallback_rate_eval_seed": float(np.mean([a["fallback_used"] for a in sampled if a["seed"] == G["eval_seed"]])),
        "greedy_accepted": {a["profile_key"]: a["accepted"] for a in audit if a["decoding"] == "greedy"},
        "rejections_by_category_sampled": cat_counts,
        "rates_by_category_sampled": {c: cat_counts.get(c, 0) / len(sampled) for c in
                                      ("MALFORMED", "TRUNCATED", "MISSING", "CONTRADICTION", "UNSUPPORTED_NUMBER",
                                       "LATENCY_MISSTATEMENT", "UNSUPPORTED_DETAIL")},
        "truncated_share_sampled": float(np.mean([a["finish_reason"] == "length" for a in sampled]))}
    with open(rd / "audit_log.jsonl", "x", encoding="utf-8") as f:
        for a in audit:
            f.write(json.dumps(a) + "\n")

    # ---- 2. corruption suite (implementation check) and valid variants
    suite = {}
    for kind, expect in TYPES.items():
        det = []
        for i, p in enumerate(P):
            txt, fin = corrupt(p, kind, i)
            v = validate_context(txt, p, fin)
            det.append({"rejected": not v.accepted, "expected_category_found": expect in v.categories})
        suite[kind] = {"n": len(det), "recall": float(np.mean([d["rejected"] for d in det])),
                       "category_accuracy": float(np.mean([d["expected_category_found"] for d in det]))}
    vv = [(p, t) for p in P for t in valid_variants(p)]
    fr = [not validate_context(t, p).accepted for p, t in vv]
    out["corruption_suite"] = {"types": suite, "valid_variants": {"n": len(vv), "falsely_rejected": int(sum(fr)),
                                                                  "false_rejection_rate": float(np.mean(fr))}}

    # ---- 3. author-labelled real outputs
    lab = {(x["profile"], x["seed"]): x for x in labels_g["items"]}
    rows = [(a, lab[(a["profile_key"], a["seed"])]) for a in audit if (a["profile_key"], a["seed"]) in lab]
    out["real_grounded_detection"] = detection([not a["accepted"] for a, _ in rows], [bool(l["errors"]) for _, l in rows])
    out["real_grounded_detection"]["per_category_recall"] = {
        c: {"n": n, "detected": d, "recall": d / n if n else None} for c in sorted({e for _, l in rows for e in l["errors"]})
        for n, d in [(sum(c in l["errors"] for _, l in rows), sum(c in l["errors"] and not a["accepted"] for a, l in rows))]}
    out["real_grounded_detection"]["missed"] = [{"profile": a["profile_key"], "seed": a["seed"], "text": a["raw_output"],
                                                 "author_errors": l["errors"]} for a, l in rows if l["errors"] and a["accepted"]]
    out["real_grounded_detection"]["false_rejections"] = [{"profile": a["profile_key"], "seed": a["seed"], "text": a["raw_output"],
                                                           "reasons": a["reasons"]} for a, l in rows if not l["errors"] and not a["accepted"]]
    arch = archived(cfg)["profiles"]
    la = {(x["profile"], x["paraphrase"]): x for x in labels_a["items"]}
    ar = []
    for k in keys:
        for r in arch[k]["paraphrases"]:
            v = validate_context(r["text"], byk[k], r["finish_reason"], require_slots=False)
            ar.append((not v.accepted, bool(la[(k, r["paraphrase"])]["errors"]), sorted(v.categories), la[(k, r["paraphrase"])]["errors"]))
    out["archived_v2_content_audit"] = detection([a[0] for a in ar], [a[1] for a in ar])
    out["archived_v2_content_audit"]["author_error_rate"] = float(np.mean([a[1] for a in ar]))
    out["archived_v2_content_audit"]["author_error_counts"] = {c: sum(c in a[3] for a in ar) for c in sorted({e for a in ar for e in a[3]})}
    out["archived_v2_content_audit"]["validator_reject_rate"] = float(np.mean([a[0] for a in ar]))

    # ---- 4. representations
    enc = MiniLMEncoder(EncoderConfig(model_dir=str(REPO / cfg["encoder_model_dir"]), revision=cfg["encoder_revision"]))
    enc_s = []

    def emb(text):
        v, s = enc.encode(text)
        enc_s.append(s)
        return v.astype("f8")
    old = {k: {r["paraphrase"]: r["text"] for r in arch[k]["paraphrases"]} for k in keys}
    for r in gen["old_prompt"]:
        if r["seed"] not in old[r["profile"]]:
            old[r["profile"]][r["seed"]] = r["text"]
    all_seeds = sorted(set(train_seeds) | set(held_seeds))
    E2 = {k: {s: emb(old[k][s]) for s in all_seeds} for k in keys}
    pca = archived(cfg)["pca"]
    mu, W, sc = np.array(pca["mean"]), np.array(pca["components"]), pca["scale"]
    E1 = {k: {s: (E2[k][s] - mu) @ W.T / sc for s in all_seeds} for k in keys}
    tab = archived(cfg)["llm_table_pca"]
    out["e1_pca_reproduces_archive_max_abs_diff"] = float(max(np.abs(np.array(tab[k][s]) - E1[k][s]).max() for k in keys for s in range(6)))
    raw = {(a["profile_key"], a["seed"]): a for a in audit if a["decoding"] == "sampled"}
    E3 = {k: {s: emb(raw[(k, s)]["raw_output"]) for s in all_seeds} for k in keys}
    E4 = {k: {s: emb(raw[(k, s)]["final_text"]) for s in all_seeds} for k in keys}
    ET = {k: {s: emb(canonical_text(byk[k])) for s in all_seeds} for k in keys}
    E6 = {k: {s: structured_vector(byk[k]).astype("f8") for s in all_seeds} for k in keys}
    arms = {"E1_existing_llm_pca8": E1, "E2_existing_llm_384": E2, "E3_grounded_raw_384": E3,
            "E4_grounded_validated_fallback_384": E4, "E4T_template_only_384": ET, "E6_structured_7": E6}
    out["representation"] = {n: rep_metrics(E, keys, train_seeds, held_seeds, trk, hok) for n, E in arms.items()}
    out["representation_note"] = ("E4-T and E6 are one fixed vector per profile (no paraphrase variation): identification "
                                  "is trivially perfect and within-profile cosine is 1; they are references, not LLM results.")
    det_ok = {k: v["greedy_identical"] and v["seed0_identical"] for k, v in gen["determinism"].items()}
    out["embedding_consistency"] = {"generation_deterministic_all_profiles": all(det_ok.values()),
                                    "reencode_identical": bool(np.allclose(emb(canonical_text(P[0])), ET[P[0].key][0]))}

    # ---- 5. costs
    gs = [r["generation_s"] for r in gen["grounded"]]
    go = [r["generation_s"] for r in gen["old_prompt"]]
    out["cost"] = {"tinyllama_load_s": gen["llm_load_s"], "minilm_load_s": enc.load_seconds,
                   "grounded_generation_s": {"mean": float(np.mean(gs)), "max": float(np.max(gs)), "n": len(gs)},
                   "old_prompt_generation_s": {"mean": float(np.mean(go)), "max": float(np.max(go)), "n": len(go)},
                   "encoding_s": {"mean": float(np.mean(enc_s)), "max": float(np.max(enc_s)), "n": len(enc_s)},
                   "validation_s_per_text": None,
                   "end_to_end_offline_per_context_s": float(np.mean(gs) + np.mean(enc_s)),
                   "generate_phase_elapsed_s": gen["elapsed_s"], "generate_phase_peak_rss_mb": gen["peak_rss_mb"],
                   "model_storage_mb": {"tinyllama_gguf": (REPO / cfg["tinyllama_file"]).stat().st_size / 2**20,
                                        "minilm_dir": sum(f.stat().st_size for f in (REPO / cfg["encoder_model_dir"]).rglob("*") if f.is_file()) / 2**20},
                   "online_decision_cost": "context vectors are precomputed per episode; the PPO decision step only reads a cached vector"}
    t0 = time.perf_counter()
    for a in audit:
        validate_context(a["raw_output"], byk[a["profile_key"]], a["finish_reason"])
    out["cost"]["validation_s_per_text"] = (time.perf_counter() - t0) / len(audit)

    # ---- 6. E7 extraction
    bench = yaml.safe_load((REPO / cfg["e7"]["benchmark"]).read_text(encoding="utf-8"))["statements"]
    ex = {r["id"]: r for r in gen["e7"]}
    e7rows = []
    for it in bench:
        target = tuple(it["target"]) if it.get("target") else None
        v = validate_extraction(it["text"], ex[it["id"]]["text"])
        b = rule_baseline(it["text"])
        e7rows.append({"id": it["id"], "kind": it["kind"], "target": target, "llm_raw": ex[it["id"]]["text"],
                       "llm_validated": v, "rule": b})

    def e7_summary(get):
        clear = [r for r in e7rows if r["target"]]
        rej = [r for r in e7rows if not r["target"]]
        acc_c = [get(r) for r in clear]
        correct = [a is not None and tuple(a) == r["target"] for a, r in zip(acc_c, clear)]
        wrong_clear = sum(a is not None and tuple(a) != r["target"] for a, r in zip(acc_c, clear))
        wrong_rej = sum(get(r) is not None for r in rej)
        return {"n_clear": len(clear), "n_should_reject": len(rej),
                "clear_accept_rate": float(np.mean([a is not None for a in acc_c])),
                "clear_correct_rate": float(np.mean(correct)),
                "accuracy_among_accepted_clear": float(np.sum(correct) / max(1, sum(a is not None for a in acc_c))),
                "correct_rejection_rate": float(1 - wrong_rej / len(rej)),
                "wrong_accept_count": int(wrong_clear + wrong_rej), "wrong_accept_rate": float((wrong_clear + wrong_rej) / len(e7rows)),
                "by_kind_correct": {k: float(np.mean([(get(r) is None) if not r["target"] else (get(r) is not None and tuple(get(r)) == r["target"])
                                                      for r in e7rows if r["kind"] == k])) for k in sorted({r["kind"] for r in e7rows})}}

    def raw_get(r):
        from context.grounded import parse_extraction
        s = parse_extraction(r["llm_raw"])
        lv, pf = s.get("budget"), s.get("preference")
        return (lv, pf) if lv in LEVELS and pf in PREFERENCES else None
    e7_lat = [r["generation_s"] for r in gen["e7"]]
    out["e7"] = {"llm_raw_no_validator": e7_summary(raw_get),
                 "llm_with_validator": e7_summary(lambda r: r["llm_validated"]["config"]),
                 "rule_baseline": e7_summary(lambda r: r["rule"]["config"]),
                 "extraction_s": {"mean": float(np.mean(e7_lat)), "max": float(np.max(e7_lat))},
                 "note": "author-written controlled benchmark; NOT a user study"}
    jdump(rd / "e7_rows.json", e7rows)

    # ---- 7. gates (pre-registered)
    gt = cfg["gates"]
    rg, cs = out["real_grounded_detection"], out["corruption_suite"]
    s1 = {"corruption_recall_each_type_ge": all(v["recall"] >= gt["s1_recall_min"] for v in cs["types"].values()),
          "valid_variant_false_rejection_le": cs["valid_variants"]["false_rejection_rate"] <= gt["s1_false_rejection_max"],
          "real_error_free_false_rejection_le": (rg["false_rejection_rate"] is not None and
                                                 rg["false_rejection_rate"] <= gt["s1_false_rejection_max"])}
    r4 = out["representation"]["E4_grounded_validated_fallback_384"]["heldout_seed_identification"]["accuracy"]
    r1 = out["representation"]["E1_existing_llm_pca8"]["heldout_seed_identification"]["accuracy"]
    acc_rate = 1 - out["reliability_grounded"]["fallback_rate_sampled"]
    s2 = {"E4_heldout_identification_ge": r4 >= gt["s2_identification_min"], "E4_gt_E1": r4 > r1,
          "E4_accepted_rate_ge": acc_rate >= gt["s2_accepted_rate_min"]}
    e7g = {"wrong_accept_rate_le": out["e7"]["llm_with_validator"]["wrong_accept_rate"] <= gt["e7_wrong_accept_max"]}
    out["gates"] = {"S1": {"criteria": s1, "passed": all(s1.values())}, "S2": {"criteria": s2, "passed": all(s2.values()),
                    "values": {"E4": r4, "E1": r1, "accepted_rate": acc_rate}},
                    "E7": {"criteria": e7g, "passed": all(e7g.values())}}

    # ---- 8. context tables for later PPO (seeds 0-4 training, 5 evaluation); not used yet
    ppo_seeds = sorted(set(train_seeds) | {G["eval_seed"]})
    np.savez(rd / "context_tables.npz", keys=np.array(keys), seeds=np.array(ppo_seeds),
             **{n: np.stack([[E[k][s] for s in ppo_seeds] for k in keys]) for n, E in
                (("E2", E2), ("E3", E3), ("E4", E4), ("E4T", ET))})
    out["analyse_elapsed_s"] = time.perf_counter() - t_all
    out["analyse_peak_rss_mb"] = peak_rss_mb()
    jdump(rd / "metrics.json", out)
    with open(rd / "representation_summary.csv", "x", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(["arm", "dim", "within_cos_mean", "between_cos_mean", "between_cos_max", "heldout_id_acc", "heldout_n",
                    "lopo_acc", "probe_level_heldout_profiles", "probe_pref_heldout_profiles"])
        for n, m in out["representation"].items():
            pl = m["linear_probe"].get("level", {}).get("heldout_profiles_heldout_seeds", {}).get("accuracy")
            pp = m["linear_probe"].get("preference", {}).get("heldout_profiles_heldout_seeds", {}).get("accuracy")
            w.writerow([n, m["dim"], round(m["within_profile_cosine"]["mean"], 4), round(m["between_profile_cosine"]["mean"], 4),
                        round(m["between_profile_cosine"]["max"], 4), round(m["heldout_seed_identification"]["accuracy"], 4),
                        m["heldout_seed_identification"]["n"], round(m["leave_one_out_identification_training_seeds"]["accuracy"], 4), pl, pp])
    print(json.dumps({k: out[k] for k in ("gates", "reliability_grounded", "corruption_suite", "real_grounded_detection",
                                          "e7", "e1_pca_reproduces_archive_max_abs_diff")}, indent=1, default=str)[:9000])


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=("pilot", "generate", "analyse"), required=True)
    ap.add_argument("--run-id", required=True)
    a = ap.parse_args(argv)
    cfg = load_cfg()
    rd = REPO / cfg["results_root"] / a.run_id
    rd.mkdir(parents=True, exist_ok=True)
    {"pilot": phase_pilot, "generate": phase_generate, "analyse": phase_analyse}[a.phase](cfg, rd)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
