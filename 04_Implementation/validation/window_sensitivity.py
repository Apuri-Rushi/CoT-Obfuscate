"""Window-duration and sequence-length sensitivity (descriptive statistics only).

For each post-event duration, rebuilds the windows in memory with the production pipeline
and reports, per device|event class: usable (non-empty) event windows, empty-window rates
for event and background windows, and truncation rates at several sequence limits.

Only TRAIN and VAL windows are used, so configuration decisions never look at the test
split. No model is trained; nothing is written to 02_Datasets/processed/.

Usage:
    python 04_Implementation/validation/window_sensitivity.py
"""
from __future__ import annotations

import argparse
import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
REPO = HERE.parents[2]

from traffic.feature_extractor import SUMMARY_FEATURE_NAMES  # noqa: E402
from traffic.preprocessing import build_dataset, load_config  # noqa: E402

COUNT = SUMMARY_FEATURE_NAMES.index("all_count")


def analyse(cfg: dict, post_values, seq_limits, splits=("train", "val")) -> dict:
    out = {"splits_used": list(splits), "post_event_s": list(post_values),
           "sequence_limits": list(seq_limits), "pre_event_s": cfg["windows"]["pre_event_s"],
           "by_window": {}}
    for post in post_values:
        c = copy.deepcopy(cfg)
        c["windows"]["post_event_s"] = float(post)
        a = build_dataset(c, base=REPO)["arrays"]
        keep = np.isin(a["split"], splits)
        cls = (a["device"] + "|" + a["event_type"])[keep]
        kind, n = a["kind"][keep], a["summary_X"][keep, COUNT]
        capture = a["capture_id"][keep]
        per_class = {}
        # class key = device|event category of the *event* windows of each capture
        for cid in np.unique(capture):
            m = capture == cid
            ev, bg = m & (kind == "event"), m & (kind == "background")
            label = str(cls[ev][0])
            per_class[label] = {
                "event_windows": int(ev.sum()),
                "usable_event_windows": int((n[ev] > 0).sum()),
                "empty_event_rate": round(float((n[ev] == 0).mean()), 4),
                "empty_background_rate": round(float((n[bg] == 0).mean()), 4),
                "median_pkts_event": float(np.median(n[ev])),
                "p95_pkts_event": float(np.percentile(n[ev], 95)),
                "max_pkts_event": int(n[ev].max()),
                "median_pkts_background": float(np.median(n[bg])),
                "truncated_event_rate": {str(L): round(float((n[ev] > L).mean()), 4)
                                         for L in seq_limits},
            }
        usable = np.array([v["usable_event_windows"] for v in per_class.values()])
        ev_all, bg_all = kind == "event", kind == "background"
        out["by_window"][str(post)] = {
            "per_class": per_class,
            "overall": {
                "event_windows": int(ev_all.sum()),
                "empty_event_rate": round(float((n[ev_all] == 0).mean()), 4),
                "empty_background_rate": round(float((n[bg_all] == 0).mean()), 4),
                "truncated_event_rate": {str(L): round(float((n[ev_all] > L).mean()), 4)
                                         for L in seq_limits},
                "usable_per_class_min": int(usable.min()),
                "usable_per_class_max": int(usable.max()),
                "class_balance_min_over_max": round(float(usable.min() / usable.max()), 4),
            },
        }
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO / "05_Experiments/configs/traffic_config.yaml")
    ap.add_argument("--post", type=float, nargs="+", default=[5, 10, 15, 30])
    ap.add_argument("--limits", type=int, nargs="+", default=[100, 200, 500])
    ap.add_argument("--out", type=Path, default=REPO / "07_Documentation/validation/window_sensitivity.json")
    args = ap.parse_args(argv)
    res = analyse(load_config(args.config), args.post, args.limits)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")

    print(f"splits used: {res['splits_used']}  (test split not inspected)")
    print(f"{'post_s':>6} {'emptyEv':>8} {'emptyBg':>8} " +
          " ".join(f"trunc@{L:<4d}" for L in args.limits) + "  usable/class min..max  balance")
    for post, r in res["by_window"].items():
        o = r["overall"]
        print(f"{post:>6} {o['empty_event_rate']:8.3f} {o['empty_background_rate']:8.3f} " +
              " ".join(f"{o['truncated_event_rate'][str(L)]:10.3f}" for L in args.limits) +
              f"  {o['usable_per_class_min']:4d}..{o['usable_per_class_max']:<4d}       {o['class_balance_min_over_max']:.2f}")
    print("\nper class: empty event rate | trunc@100 / @200 / @500 | median pkts (event)")
    classes = list(next(iter(res["by_window"].values()))["per_class"])
    print(f"{'class':42s} " + " ".join(f"{'post=' + p:>34s}" for p in res["by_window"]))
    for c in classes:
        cells = []
        for p, r in res["by_window"].items():
            v = r["per_class"][c]
            t = v["truncated_event_rate"]
            cells.append(f"{v['empty_event_rate']:.2f} | {t['100']:.2f}/{t['200']:.2f}/{t['500']:.2f} | {v['median_pkts_event']:5.0f}")
        print(f"{c:42s} " + " ".join(f"{x:>34s}" for x in cells))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
