"""Investigate device frames larger than a standard Ethernet frame (1514 bytes w/o FCS).

Hypothesis under test: oversize frames are produced by segmentation/receive offload on
the capturing router (GSO/TSO on transmit, GRO on receive), i.e. several on-wire TCP
segments recorded as one frame. Evidence collected per oversize frame:

* protocol (offload aggregation applies to TCP);
* IP total-length field consistent with the captured frame length (aggregation rewrites it);
* TCP payload is an exact multiple of the flow's MSS, estimated as the largest TCP payload
  seen in non-oversize frames of the same flow and direction.

Only packets before each capture's test period (first test event - pre_event_s) are used.
Descriptive only; nothing is modified.

Usage:
    python 04_Implementation/validation/packet_size_report.py
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
REPO = HERE.parents[2]

from traffic.dataset_loader import (discover_captures, iter_pcap, mac_to_int,  # noqa: E402
                                    parse_event_timestamps)
from traffic.preprocessing import load_config  # noqa: E402

ETH_MAX = 1514


def scan(pcap: Path, mac: str, t_end: float) -> list[tuple]:
    mb = mac_to_int(mac).to_bytes(6, "big")
    rows = []
    for ts, incl, orig, d in iter_pcap(pcap):
        if ts >= t_end:
            continue
        out = d[6:12] == mb
        if not out and d[0:6] != mb:
            continue
        off = 18 if d[12:14] == b"\x81\x00" else 14
        et = d[off - 2:off]
        proto, ip_len, tcp_pl, flow = None, None, None, None
        if et == b"\x08\x00" and len(d) >= off + 20:
            ihl = (d[off] & 0x0F) * 4
            ip_len = int.from_bytes(d[off + 2:off + 4], "big")
            proto = d[off + 9]
            if proto == 6 and len(d) >= off + ihl + 13:
                th = (d[off + ihl + 12] >> 4) * 4
                tcp_pl = ip_len - ihl - th
                flow = (d[off + 12:off + 16], d[off + 16:off + 20],
                        d[off + ihl:off + ihl + 2], d[off + ihl + 2:off + ihl + 4])
        elif et == b"\x86\xdd" and len(d) >= off + 40:
            proto = d[off + 6]
            ip_len = int.from_bytes(d[off + 4:off + 6], "big") + 40
            if proto == 6 and len(d) >= off + 53:
                th = (d[off + 52] >> 4) * 4
                tcp_pl = ip_len - 40 - th
                flow = (d[off + 8:off + 24], d[off + 24:off + 40],
                        d[off + 40:off + 42], d[off + 42:off + 44])
        rows.append((orig, 1 if out else -1, proto, ip_len, off, tcp_pl, flow))
    return rows


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=Path, default=REPO / "05_Experiments/configs/traffic_config.yaml")
    ap.add_argument("--out", type=Path, default=REPO / "07_Documentation/validation/packet_sizes.json")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    root = REPO / cfg["dataset"]["root"]
    index = {c.relative_pcap: c for c in discover_captures(root)}
    fr = cfg["split"]["fractions"]
    pre = float(cfg["windows"]["pre_event_s"])
    report = {"scope": "device frames before the first test-split event window", "captures": {}}
    tot = collections.Counter()
    for e in cfg["captures"]:
        cap = index[e["pcap"]]
        ev = parse_event_timestamps(cap.timestamps_path, cfg["dataset"]["timezone"])
        c2 = int(round((fr[0] + fr[1]) * len(ev)))
        rows = scan(cap.pcap_path, e["device_mac"], ev[c2] - pre)
        sizes = np.array([r[0] for r in rows])
        mss = collections.defaultdict(int)
        for orig, dirn, proto, ip_len, off, pl, flow in rows:
            if orig <= ETH_MAX and pl:
                mss[(flow, dirn)] = max(mss[(flow, dirn)], pl)
        big = [r for r in rows if r[0] > ETH_MAX]
        n_tcp = sum(r[2] == 6 for r in big)
        n_len_ok = sum(r[3] is not None and r[3] + r[4] == r[0] for r in big)
        mult = [r for r in big if r[2] == 6 and r[5] and mss.get((r[6], r[1]), 0) > 0]
        n_mult = sum(r[5] % mss[(r[6], r[1])] == 0 for r in mult)
        rec = {
            "interface": cap.interface,
            "device_frames": len(rows),
            "frame_len_p50_p99_max": [float(np.percentile(sizes, 50)),
                                      float(np.percentile(sizes, 99)), int(sizes.max())],
            "oversize_frames": len(big),
            "oversize_fraction": round(len(big) / len(rows), 4) if rows else 0.0,
            "oversize_bytes_fraction": round(float(sizes[sizes > ETH_MAX].sum() / sizes.sum()), 4),
            "oversize_outbound": sum(r[1] == 1 for r in big),
            "oversize_inbound": sum(r[1] == -1 for r in big),
            "oversize_tcp": n_tcp,
            "oversize_iplen_consistent": n_len_ok,
            "oversize_tcp_with_flow_mss": len(mult),
            "oversize_payload_multiple_of_mss": n_mult,
        }
        report["captures"][cap.capture_id] = rec
        for k in ("device_frames", "oversize_frames", "oversize_tcp", "oversize_iplen_consistent",
                  "oversize_tcp_with_flow_mss", "oversize_payload_multiple_of_mss",
                  "oversize_outbound", "oversize_inbound"):
            tot[k] += rec[k]
    report["totals"] = dict(tot)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(report, indent=1), encoding="utf-8")
    print(f"{'capture':52s} {'if':5s} {'frames':>7s} {'>1514':>6s} {'frac':>6s} {'bytes%':>6s} {'out/in':>9s} {'tcp':>5s} {'lenOK':>5s} {'xMSS':>9s} {'max':>6s}")
    for cid, r in report["captures"].items():
        print(f"{cid.split('/')[-1][:52]:52s} {r['interface']:5s} {r['device_frames']:7d} {r['oversize_frames']:6d} "
              f"{r['oversize_fraction']:6.3f} {100*r['oversize_bytes_fraction']:6.1f} "
              f"{r['oversize_outbound']:4d}/{r['oversize_inbound']:<4d} {r['oversize_tcp']:5d} "
              f"{r['oversize_iplen_consistent']:5d} {r['oversize_payload_multiple_of_mss']:4d}/{r['oversize_tcp_with_flow_mss']:<4d} "
              f"{r['frame_len_p50_p99_max'][2]:6d}")
    print("totals:", dict(tot))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
