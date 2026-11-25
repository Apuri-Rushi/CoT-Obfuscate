"""Post-build checks for a processed dataset (Milestone 1 freeze).

Checks (each PASS/FAIL, non-zero exit on any FAIL):
  mappings        accepted mappings have mac_verified true and a verified_* method; the
                  verification method (same vs other capture) is preserved per capture
  unverified      unverified captures are present and identifiable per window
  responses       no device response is cut off by the window end: for every event, the first
                  device packet at or after (t - pre) and before the next event's window lies
                  inside [t - pre, t + post); also reports how many would be lost at 15 s
  sequence        sequence arrays have <= sequence_length packets; truncation count reported
  splits          per capture, train / val / test windows do not overlap or interleave in time
  scalers         saved scalers equal a fresh fit on training rows only
  raw_hashes      SHA-256 of raw files equals a reference manifest (optional)

Usage:
    python 04_Implementation/validation/check_processed_dataset.py <processed_dir> \
        [--reference-manifest old_manifest.json] [--out report.json]
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))

from traffic.preprocessing import fit_standardizer  # noqa: E402

ORDER = {"train": 0, "val": 1, "test": 2}


def _safe(cid: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", cid)


def run_checks(out_dir: Path, reference_manifest: Path | None = None) -> dict:
    man = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    cfg = man["config"]
    pre, post = cfg["windows"]["pre_event_s"], cfg["windows"]["post_event_s"]
    L = cfg["features"]["sequence_length"]
    w = dict(np.load(out_dir / "windows.npz", allow_pickle=False))
    sc = dict(np.load(out_dir / "scalers.npz", allow_pickle=False))
    res: dict = {"processed_dir": str(out_dir), "config_post_event_s": post,
                 "config_sequence_length": L, "checks": {}}

    # mappings ---------------------------------------------------------------------------
    caps = man["captures"]
    acc = [c for c in caps if c["mac_verified"]]
    bad = [c["capture_id"] for c in acc if not c["mac_verification"].startswith("verified_")]
    methods = {c["capture_id"]: c["mac_verification"] for c in acc}
    res["checks"]["mappings"] = {
        "pass": not bad, "accepted_captures": len(acc),
        "accepted_device_identities": sorted({c["device"] for c in acc}),
        "by_method": {m: sum(v == m for v in methods.values()) for m in sorted(set(methods.values()))},
        "accepted_without_verified_method": bad}

    # unverified -------------------------------------------------------------------------
    unv = [c for c in caps if not c["mac_verified"]]
    unv_windows = int((~w["mac_verified"]).sum())
    expected = sum(int((w["capture_id"] == c["capture_id"]).sum()) for c in unv)
    res["checks"]["unverified"] = {
        "pass": unv_windows == expected and all(
            set(w["mac_verification"][w["capture_id"] == c["capture_id"]]) == {"unverified"} for c in unv),
        "captures": [c["capture_id"] for c in unv], "windows": unv_windows,
        "devices": sorted({c["device"] for c in unv})}

    # responses --------------------------------------------------------------------------
    lost, lost_at_15, delays, n_events = [], 0, [], 0
    for c in caps:
        cid = c["capture_id"]
        tr = np.load(out_dir / "device_traces" / f"{_safe(cid)}.npz")
        t = tr["times"]
        m = (w["capture_id"] == cid) & (w["kind"] == "event")
        anchors = np.sort(w["anchor_ts"][m])
        for i, a in enumerate(anchors):
            n_events += 1
            limit = anchors[i + 1] - pre if i + 1 < len(anchors) else np.inf
            j = np.searchsorted(t, a - pre)
            if j >= len(t) or t[j] >= limit:
                continue                      # no device packet before the next trigger
            d = float(t[j] - a)
            delays.append(d)
            if d >= post:
                lost.append({"capture_id": cid, "event_index": i, "first_packet_delay_s": d})
            if d >= 15.0:
                lost_at_15 += 1
    res["checks"]["responses"] = {
        "pass": not lost, "events": n_events, "events_with_a_response": len(delays),
        "responses_outside_window": len(lost), "examples": lost[:10],
        "would_be_outside_15s_window": lost_at_15,
        "first_packet_delay_s_max": max(delays) if delays else None}

    # sequence ---------------------------------------------------------------------------
    seq = w["sequence_X"]
    res["checks"]["sequence"] = {
        "pass": seq.shape[1] == L and int(w["sequence_mask"].sum(axis=1).max()) <= L,
        "shape": list(seq.shape), "max_valid_packets": int(w["sequence_mask"].sum(axis=1).max()),
        "windows_truncated": int((w["sequence_truncated"] > 0).sum())}

    # splits -----------------------------------------------------------------------------
    viol = []
    for cid in np.unique(w["capture_id"]):
        m = w["capture_id"] == cid
        sp = w["split"][m]
        starts, ends = w["anchor_ts"][m] - pre, w["anchor_ts"][m] + post
        present = [s for s in ("train", "val", "test") if (sp == s).any()]
        for a, b in zip(present, present[1:]):
            if ends[sp == a].max() > starts[sp == b].min():
                viol.append({"capture_id": str(cid), "between": [a, b]})
    res["checks"]["splits"] = {
        "pass": not viol, "violations": viol,
        "windows_per_split": {s: int((w["split"] == s).sum()) for s in ("train", "val", "test", "excluded")}}

    # scalers ----------------------------------------------------------------------------
    tr_rows = w["split"] == "train"
    m1, s1 = fit_standardizer(w["summary_X"][tr_rows])
    q = w["sequence_X"][tr_rows][w["sequence_mask"][tr_rows]].astype("f8")
    m2, s2 = fit_standardizer(q)
    ok = all(np.allclose(x, y) for x, y in ((m1, sc["summary_mean"]), (s1, sc["summary_std"]),
                                             (m2, sc["sequence_mean"]), (s2, sc["sequence_std"])))
    res["checks"]["scalers"] = {"pass": bool(ok), "train_rows": int(tr_rows.sum())}

    # raw hashes -------------------------------------------------------------------------
    if reference_manifest is not None:
        ref = {r["path"]: r["sha256"] for r in json.loads(reference_manifest.read_text(encoding="utf-8"))["raw_files"]}
        cur = {r["path"]: r["sha256"] for r in man["raw_files"]}
        common = sorted(set(ref) & set(cur))
        diff = [p for p in common if ref[p] != cur[p]]
        res["checks"]["raw_hashes"] = {"pass": not diff and bool(common), "compared": len(common),
                                       "mismatched": diff}
    res["all_pass"] = all(v["pass"] for v in res["checks"].values())
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("processed_dir", type=Path)
    ap.add_argument("--reference-manifest", type=Path)
    ap.add_argument("--out", type=Path)
    args = ap.parse_args(argv)
    res = run_checks(args.processed_dir, args.reference_manifest)
    if args.out:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(res, indent=1), encoding="utf-8")
    for k, v in res["checks"].items():
        print(f"{'PASS' if v['pass'] else 'FAIL'}  {k:11s} " +
              json.dumps({x: y for x, y in v.items() if x not in ("pass", "examples")}))
    print("ALL PASS" if res["all_pass"] else "SOME CHECKS FAILED")
    return 0 if res["all_pass"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
