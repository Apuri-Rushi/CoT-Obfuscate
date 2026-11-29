"""Paper tables: verbatim Markdown extracts from the manuscript + full-precision CSVs regenerated from ARCHIVED results,
with a cross-check that every number printed in the manuscript equals the archived value at the printed precision.

    .venv/Scripts/python.exe 07_Documentation/paper_assets/07_paper_generation/make_paper_tables.py

Outputs: 03_tables/final/table{1..7}.md (exact manuscript text), 03_tables/final/table{1..6}.csv (full precision,
with source file per row), 03_tables/source/table_check.json (cell-by-cell comparison).
No value is recomputed by a new analysis: the CSVs read the stored statistics (analysis_stage2.json, analysis.json,
attack_results.json, metrics.json, summary.json, M1/M2 result JSON). Table 7 is qualitative (hypothesis outcomes).
"""
from __future__ import annotations

import csv
import json
import re
from pathlib import Path

import numpy as np

ASSETS = Path(__file__).resolve().parents[1]
REPO = ASSETS.parents[1]
RES = REPO / "05_Experiments/results"
MAN = ASSETS / "01_manuscript/cot_obfuscate_paper.md"
FIN, SRC = ASSETS / "03_tables/final", ASSETS / "03_tables/source"


def J(p):
    return json.loads((RES / p).read_text(encoding="utf-8"))


def extract_tables(text: str) -> dict:
    """{n: [table lines]} for every '**Table n.**' caption: the first Markdown table after the caption."""
    lines = text.splitlines()
    out = {}
    for i, ln in enumerate(lines):
        m = re.match(r"^\*\*Table (\d+)\.\*\*", ln)
        if not m:
            continue
        j = i + 1
        while j < len(lines) and not lines[j].startswith("|"):
            j += 1
        k = j
        while k < len(lines) and lines[k].startswith("|"):
            k += 1
        out[int(m.group(1))] = {"caption": ln, "lines": lines[j:k]}
    return out


NUM = re.compile(r"[+\-−]?\d+(?:\.\d+)?")


def numbers(s: str) -> list[float]:
    return [float(x.replace("−", "-")) for x in NUM.findall(s.replace("df = 2", "").replace("95 %", ""))]


# ------------------------------------------------------------------------------------------- data rows
def t1():
    rows = []
    for mode in ("within_session", "remote_holdout"):
        cnn = J(f"cnn_baseline/20261119_m2_cnn/{mode}__summary.json")
        for kind in ("event", "background"):
            rf = J(f"rf_baseline/20261118_m1_rf/{mode}__{kind}.json")["metrics"]["test"]
            c = cnn["kinds"][kind]["test"]["macro_f1"]
            rows.append({"protocol": mode, "windows": kind, "n": rf["n"], "rf_accuracy": rf["accuracy"], "rf_macro_f1": rf["macro_f1"],
                         "cnn_macro_f1_mean": c["mean"], "cnn_macro_f1_sd": c["std"],
                         "source": f"rf_baseline/20261118_m1_rf/{mode}__{kind}.json; cnn_baseline/20261119_m2_cnn/{mode}__summary.json"})
    printed = [[r["n"], r["rf_accuracy"], r["rf_macro_f1"], r["cnn_macro_f1_mean"], r["cnn_macro_f1_sd"]] for r in rows]
    return rows, printed, [None, 3, 3, 3, 3]


def t2():
    s = J("adaptive_obfuscation/20261126_m4_adaptive/summary.json")
    rows, printed = [], []
    for kind, cond in (("event", "original"), ("event", "dummy_medium"), ("event", "combined_medium_uniform"),
                       ("background", "original"), ("background", "dummy_medium")):
        k = f"within_session|{kind}|{cond}"
        dm, fm, ot = s["design_M"][k], s["frozen_M"].get(k), s["overhead_T"].get(k)
        fr = fm["frozen_cnn_macro_f1"] if fm else dm["cnn_test_macro_f1"]      # original: frozen = M2 = adaptive
        ov = ot["window_byte_overhead"]["mean"] if ot else 0.0
        r = {"windows": kind, "condition": cond, "adaptive_rf_mean": dm["rf_test_macro_f1"]["mean"], "adaptive_rf_sd": dm["rf_test_macro_f1"]["std"],
             "frozen_cnn_mean": fr["mean"], "frozen_cnn_sd": fr["std"], "adaptive_cnn_mean": dm["cnn_test_macro_f1"]["mean"],
             "adaptive_cnn_sd": dm["cnn_test_macro_f1"]["std"], "window_byte_overhead_designT": ov,
             "source": "adaptive_obfuscation/20261126_m4_adaptive/summary.json (design_M; frozen_M; overhead_T); test split"}
        rows.append(r)
        p = [r["adaptive_rf_mean"] * 100]
        if round(r["adaptive_rf_sd"] * 100, 1) > 0:
            p.append(r["adaptive_rf_sd"] * 100)
        p += [r["frozen_cnn_mean"] * 100, r["frozen_cnn_sd"] * 100, r["adaptive_cnn_mean"] * 100, r["adaptive_cnn_sd"] * 100]
        p.append(ov * 100)
        printed.append(p)
    return rows, printed, 1


def t3():
    an = J("cc_ppo/20261127_cc_stage2/analysis_stage2.json")
    src = "cc_ppo/20261127_cc_stage2/analysis_stage2.json"
    order = [("P4 − P3 (primary)", an["primary"], None), ("P4 − marginal(P4)", an["secondary"]["P4-marginal(P4)"], "holm"),
             ("P3 − marginal(P3)", an["secondary"]["P3-marginal(P3)"], "holm"), ("P5 − P4", an["secondary"]["P5-P4"], "holm"),
             ("P5 − P5s", an["secondary"]["P5-P5shuffled"], "holm"), ("P3 − P2", an["secondary"]["P3-P2"], "holm"),
             ("P3 − heuristic", an["secondary"]["P3-heuristic"], "holm"), ("P4 − heuristic", an["secondary"]["P4-heuristic"], "holm"),
             ("P4 − marginal(P4), refitted proxy", an["refit_criterion7"]["P4-marginal(P4)_vs_refitted_proxy"], None),
             ("P4 − P3, held-out profiles", an["held_out_profiles"]["P4-P3"], None)]
    rows, printed = [], []
    for name, c, h in order:
        sl = c["seed_level"]
        r = {"comparison": name, "mean": sl["mean"], "ci_low": sl["ci"][0], "ci_high": sl["ci"][1], "p_two_sided": sl["p_two_sided"],
             "holm_p": c.get("holm_p") if h else None, "d_z": sl["d_z"], "n_seeds": sl["n"], "source": src}
        rows.append(r)
        p = [r["mean"], r["ci_low"], r["ci_high"]]
        if h:
            p.append(r["holm_p"])
        elif name.endswith("(primary)"):
            p.append(r["p_two_sided"])
        printed.append(p)
    return rows, printed, None


def t4():
    a = J("cc_adaptive_rf/20261129_arf_full/analysis.json")["primary"]
    r = {"comparison": "P4 - none, adaptive RF, event, generous/privacy-first", "mean": a["mean"], "sd": a["sd"], "ci_low": a["ci"][0],
         "ci_high": a["ci"][1], "p_two_sided": a["p_two_sided"], "d_z": a["d_z"], "per_seed_42": a["per_replicate"][0],
         "per_seed_43": a["per_replicate"][1], "per_seed_44": a["per_replicate"][2], "source": "cc_adaptive_rf/20261129_arf_full/analysis.json"}
    return [r], [[r["mean"], r["sd"], r["ci_low"], r["ci_high"], r["p_two_sided"], r["d_z"], r["per_seed_42"], r["per_seed_43"], r["per_seed_44"]]], None


def t5():
    sec = J("cc_adaptive_rf/20261129_arf_full/analysis.json")["secondary"]
    order = ["heuristic-none", "P4-none_mixed", "P3-none", "P4-none_tight-privacy", "P4-P3", "P4-none_moderate-utility",
             "P4-heuristic", "P5-P4", "P4-none_background"]
    rows = [{"id": k, "mean": sec[k]["mean"], "ci_low": sec[k]["ci"][0], "ci_high": sec[k]["ci"][1], "p_two_sided": sec[k]["p_two_sided"],
             "holm_p": sec[k]["holm_p"], "source": "cc_adaptive_rf/20261129_arf_full/analysis.json"} for k in order]
    return rows, [[r["mean"], r["ci_low"], r["ci_high"], r["holm_p"]] for r in rows], None


def t6():
    A = J("cc_adaptive_rf/20261129_arf_full/attack_results.json")["results"]
    rows, printed = [], []
    for p in ("none", "P3", "P4", "P5", "heuristic", "uniform"):
        ks = [k for k in A if k.endswith("generous-privacy-first") and k.split("__")[0].rsplit("_", 1)[0] == p]
        m = lambda kind, att: float(np.mean([A[k]["attack"][kind][att]["macro_f1"] for k in ks]))  # noqa: E731
        o = lambda f: float(np.mean([A[k]["overhead_val"][f] for k in ks]))  # noqa: E731
        r = {"policy": p, "n_replicates": len(ks), "event_adaptive_rf": m("event", "adaptive_rf"), "event_mixed_rf": m("event", "mixed_rf"),
             "event_unshaped_rf": m("event", "unshaped_rf"), "background_adaptive_rf": m("background", "adaptive_rf"),
             "added_bytes_per_s": o("added_bytes_per_s"), "byte_overhead_ratio": o("byte_overhead_ratio"),
             "source": "cc_adaptive_rf/20261129_arf_full/attack_results.json (validation, generous/privacy-first)"}
        rows.append(r)
        printed.append([r["event_adaptive_rf"], r["event_mixed_rf"], r["event_unshaped_rf"], r["background_adaptive_rf"],
                        r["added_bytes_per_s"], r["byte_overhead_ratio"]])
    return rows, printed, None


def decimals(tok: str) -> int:
    return len(tok.split(".")[1]) if "." in tok else 0


def compare(md_lines: list[str], printed: list[list], first_col_is_label: bool = True) -> dict:
    body = [ln for ln in md_lines[2:]]                      # skip header + separator
    res = {"rows": len(body), "expected_rows": len(printed), "mismatches": []}
    for i, (ln, exp) in enumerate(zip(body, printed)):
        cells = ln.split("|")[1:-1]
        if first_col_is_label:
            cells = cells[1:]
        text = " ".join(cells).replace("df = 2", "").replace("(criterion 7)", "")
        toks = NUM.findall(text)
        if len(toks) < len(exp):
            res["mismatches"].append({"row": i, "issue": f"{len(toks)} numbers printed, {len(exp)} expected", "line": ln})
            continue
        toks = toks[-len(exp):] if len(toks) > len(exp) else toks
        for t, v in zip(toks, exp):
            d = decimals(t)
            pv = float(t.replace("−", "-"))
            if v is None or abs(round(float(v), d) - pv) > 0.5 * 10 ** (-d) + 1e-12:
                res["mismatches"].append({"row": i, "printed": t, "archived": v, "line": ln})
    res["ok"] = not res["mismatches"] and res["rows"] == res["expected_rows"]
    return res


def statistical_results() -> str:
    """Full-precision statistics from the archived analysis files (05_evidence/statistical_results.md)."""
    out = ["# Statistical results (full precision, generated)", "",
           "Generated by `07_paper_generation/make_paper_tables.py` from archived analysis files. **Do not edit by hand.**",
           "", "Conventions:",
           "- The seed (or replicate) is the independent unit; n = 3 seeds; Student-t 95 % CI with df = 2.",
           "- p is two-sided. d_z = mean / sd of the per-seed differences.",
           "- Holm correction is applied within each declared secondary family.", ""]

    def block(title, src, items):
        out.extend([f"## {title}", "", f"Source: `05_Experiments/results/{src}`", "",
                    "| Comparison | n | mean | sd | 95 % CI | p | Holm p | d_z | per seed / replicate |", "|---|---|---|---|---|---|---|---|---|"])
        for name, c in items:
            s = c.get("seed_level", c)
            per = c.get("per_replicate") or [p.get("mean") for p in c.get("per_seed", [])]
            out.append(f"| {name} | {s['n']} | {s['mean']:.6f} | {s.get('sd', float('nan')):.6f} | [{s['ci'][0]:.6f}, {s['ci'][1]:.6f}] | "
                       f"{s['p_two_sided']:.6f} | {c['holm_p']:.6f} | {s['d_z']:.3f} | {', '.join(f'{x:.6f}' for x in per)} |"
                       if c.get("holm_p") is not None else
                       f"| {name} | {s['n']} | {s['mean']:.6f} | {s.get('sd', float('nan')):.6f} | [{s['ci'][0]:.6f}, {s['ci'][1]:.6f}] | "
                       f"{s['p_two_sided']:.6f} | - | {s['d_z']:.3f} | {', '.join(f'{x:.6f}' for x in per)} |")
        out.append("")
    an = J("cc_ppo/20261127_cc_stage2/analysis_stage2.json")
    block("CC-PPO Stage 2: CC return, validation, training profiles", "cc_ppo/20261127_cc_stage2/analysis_stage2.json",
          [("PRIMARY P4 - P3", an["primary"])] + [(k, v) for k, v in an["secondary"].items()]
          + [(f"held-out profiles: {k}", v) for k, v in an["held_out_profiles"].items()]
          + [("refit (criterion 7): P4 - marginal(P4) vs refitted proxy", an["refit_criterion7"]["P4-marginal(P4)_vs_refitted_proxy"]),
             ("refit, held-out profiles", an["refit_criterion7"]["held_out"])])
    a = J("cc_adaptive_rf/20261129_arf_full/analysis.json")
    block("Adaptive-RF evaluation: Δ macro-F1, validation", "cc_adaptive_rf/20261129_arf_full/analysis.json",
          [("PRIMARY P4 - none (generous/privacy-first, event, adaptive RF)", a["primary"])] + [(k, v) for k, v in a["secondary"].items()])
    out.append(f"Adaptive-RF privacy claim rule satisfied: **{a['privacy_claim_rule_satisfied']}**. "
               f"Safety: {a['safety']['total_steps_over_budget']} steps over budget, "
               f"{a['safety']['total_latency_violations']} latency violations.\n")
    m = J("llm_cc_ppo_v2/20261129_v2_ctx/metrics.json")
    out += ["## LLM-CC-PPO v2 gates", "", "Source: `05_Experiments/results/llm_cc_ppo_v2/20261129_v2_ctx/metrics.json`", "",
            "```json", json.dumps(m["gates"], indent=1), "```", "",
            "**Held-out identification** (90 items per arm):", ""]
    out += [f"- {k}: {v['heldout_seed_identification']['correct']}/{v['heldout_seed_identification']['n']} = "
            f"{v['heldout_seed_identification']['accuracy']:.6f}" for k, v in m["representation"].items()]
    out += ["", "**E7** (author-written benchmark):", ""]
    out += [f"- {arm}: wrong-accept {v['wrong_accept_count']}/60 = {v['wrong_accept_rate']:.6f}; "
            f"clear correct {v['clear_correct_rate']:.6f}" for arm, v in m["e7"].items() if isinstance(v, dict) and "wrong_accept_rate" in v]
    return "\n".join(out) + "\n"


def main() -> int:
    (ASSETS / "05_evidence").mkdir(exist_ok=True)
    (ASSETS / "05_evidence/statistical_results.md").write_text(statistical_results(), encoding="utf-8")
    FIN.mkdir(parents=True, exist_ok=True)
    SRC.mkdir(parents=True, exist_ok=True)
    tabs = extract_tables(MAN.read_text(encoding="utf-8"))
    makers = {1: t1, 2: t2, 3: t3, 4: t4, 5: t5, 6: t6}
    report = {}
    for n in range(1, 8):
        if n not in tabs:
            report[n] = {"ok": False, "issue": "table not found in manuscript"}
            continue
        (FIN / f"table{n}.md").write_text(tabs[n]["caption"] + "\n\n" + "\n".join(tabs[n]["lines"]) + "\n", encoding="utf-8")
        if n == 7:
            report[n] = {"ok": True, "note": "qualitative hypothesis outcomes; source 05_evidence/hypothesis_outcomes.md"}
            continue
        rows, printed, _ = makers[n]()
        with open(FIN / f"table{n}.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        lines = tabs[n]["lines"]
        if n == 1:            # n column is the first number of each row
            printed = [[p[0]] + p[1:] for p in printed]
        report[n] = compare(lines, printed, first_col_is_label=(n != 4))
    (SRC / "table_check.json").write_text(json.dumps(report, indent=1, default=str), encoding="utf-8")
    for n, r in report.items():
        print(f"Table {n}: {'OK' if r.get('ok') else 'CHECK'} {r.get('note', '')} "
              f"{'' if r.get('ok') else json.dumps(r.get('mismatches', r.get('issue')), default=str)[:600]}")
    return 0 if all(r.get("ok") for r in report.values()) else 1


if __name__ == "__main__":
    raise SystemExit(main())
