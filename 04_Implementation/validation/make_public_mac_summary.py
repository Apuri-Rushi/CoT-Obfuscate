"""Build the PUBLIC, redacted MAC-verification summary from the PRIVATE evidence.

Input : 07_Documentation/validation/private/mac_verification.json (git-ignored; produced by
        verify_device_macs.py), the two public pipeline configs and, for cross-checks only,
        the private device mapping (merged via load_config).
Output: 07_Documentation/validation/mac_verification_summary.json

Per capture: capture id, device, scenario, verification status/method, official script line
references, side annotation and IP->MAC binding counts/share. No MAC/IP value is copied into
the output (allow-list construction), and before writing, the text is scanned for MAC
addresses (with or without separators), IPv4, IPv6, partial octets and every identifier
recorded in the private files. Any hit aborts.

Consistency checks (abort with SummaryError):
* every capture of the main config has a record in the private evidence (else re-run
  verify_device_macs.py); other captures need matching official device-side rows;
* verified_same_capture  -> evidence from the capture itself;
  verified_other_capture -> evidence only from other captures of the same device;
  unverified             -> no device-side evidence and not accepted;
* every evidence row is device side, binding share 1.0, frames > 0, and its bound MAC equals
  the accepted private mapping MAC (compared in memory, never written).

Usage:
    python 04_Implementation/validation/make_public_mac_summary.py
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
REPO = HERE.parents[2]

from traffic.preprocessing import load_config  # noqa: E402
from traffic.privacy import find_identifiers, private_identifiers  # noqa: E402

PIPELINE_CONFIGS = [REPO / "05_Experiments/configs/traffic_config.yaml",
                    REPO / "05_Experiments/configs/traffic_config_remote_holdout.yaml"]
CAPTURE_RE = re.compile(
    r"^evaluation-datasets/(?P<scen>[\w-]+)/(?P<setting>standalone|smarthome)/(?P<device>[\w-]+)/"
    r"(?:(?P<variant>[\w-]+)/)?(?P<iface>[\w-]+)/(?P<file>[\w.-]+\.pcap)$")
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
STATUSES = ("verified_same_capture", "verified_other_capture", "unverified")


class SummaryError(RuntimeError):
    """Private evidence is missing, malformed or inconsistent with the configs."""


def capture_id(pcap: str) -> str:
    """Same format as traffic.dataset_loader.CaptureInfo.capture_id, parsed strictly."""
    m = CAPTURE_RE.match(pcap)
    if not m:
        raise SummaryError(f"unrecognised capture path: {pcap!r}")
    variant = m.group("variant")
    if variant is not None and not variant.startswith(m.group("device") + "-"):
        raise SummaryError(f"variant directory does not belong to device in {pcap!r}")
    stem = m.group("file")[:-len(".pcap")]
    parts = [m.group("scen"), m.group("setting"), m.group("device")]
    return "/".join(parts + ([variant] if variant else []) + [stem])


def _load_evidence(path: Path) -> dict:
    if not path.is_file():
        raise SummaryError(f"private evidence not found: {path} (run verify_device_macs.py first)")
    try:
        ev = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as e:
        raise SummaryError(f"{path}: invalid JSON ({e.msg})") from None
    for key in ("source", "configured_captures", "official_rows"):
        if key not in ev:
            raise SummaryError(f"{path}: missing '{key}'")
    src = ev["source"]
    for key in ("repo", "file", "sha256", "commit"):
        if not src.get(key):
            raise SummaryError(f"{path}: source.{key} missing (re-run verify_device_macs.py "
                               "with --official-commit)")
    if not COMMIT_RE.match(src["commit"]):
        raise SummaryError(f"{path}: source.commit is not a 40-hex commit id")
    for r in ev["official_rows"]:
        if not isinstance(r.get("line"), int) or "role" not in r:
            raise SummaryError(f"{path}: malformed official row {r.get('line')!r}")
    return ev


def _evidence_row(r: dict, frames: dict) -> dict:
    return {"script_line": r["line"], "side_annotation": r.get("side"),
            "evidence_capture": capture_id(r["dataset_pcap"]) if r.get("dataset_pcap") else None,
            "binding_frames": frames.get(r["line"]), "binding_share": r.get("bound_share")}


def _check(cid: str, status: str, accepted: bool, rows: list[dict], own: str,
           mapping_mac: str | None) -> None:
    if status not in STATUSES:
        raise SummaryError(f"{cid}: unknown verification status {status!r}")
    if status == "unverified":
        if rows or accepted:
            raise SummaryError(f"{cid}: unverified capture has device-side evidence or is accepted")
        return
    if not rows:
        raise SummaryError(f"{cid}: status {status} but no device-side evidence")
    own_rows = [r for r in rows if r.get("dataset_pcap") == own]
    if status == "verified_same_capture" and not own_rows:
        raise SummaryError(f"{cid}: verified_same_capture without evidence from its own capture")
    if status == "verified_other_capture" and own_rows:
        raise SummaryError(f"{cid}: verified_other_capture but evidence comes from its own capture")
    for r in rows:
        if r.get("role", "device") != "device":
            raise SummaryError(f"{cid}: evidence line {r['line']} is not device side")
        if r.get("bound_share") != 1.0 or not r.get("_frames"):
            raise SummaryError(f"{cid}: evidence line {r['line']} lacks a unique binding")
        if mapping_mac is not None and (r.get("bound_mac") or "").lower() != mapping_mac.lower():
            raise SummaryError(f"{cid}: evidence line {r['line']} binds to a different MAC "
                               "than the private mapping")


def build(private_json: Path, configs: list[Path], *, check_mapping: bool = True,
          known_identifiers: set[str] | None = None) -> dict:
    ev = _load_evidence(private_json)
    rows = ev["official_rows"]
    rows_by_line = {r["line"]: r for r in rows}
    frames = {r["line"]: r.get("bound_frames") for r in rows}
    by_pcap = {c["pcap"]: c for c in ev["configured_captures"]}
    public = [(p, yaml.safe_load(p.read_text(encoding="utf-8"))) for p in configs]
    macs = {}
    if check_mapping:
        for p, _ in public:
            macs.update({c["pcap"]: c["device_mac"] for c in load_config(p)["captures"]})
    main_pcaps = {c["pcap"] for c in public[0][1]["captures"]}
    out, seen = [], set()
    for _, cfg in public:
        for c in cfg["captures"]:
            pcap = c["pcap"]
            if pcap in seen:
                continue
            seen.add(pcap)
            cid = capture_id(pcap)
            rec = by_pcap.get(pcap)
            if rec is None and pcap in main_pcaps:
                raise SummaryError(f"{cid}: no record in the private evidence; re-run "
                                   "verify_device_macs.py for the main config")
            if rec is not None:
                if rec.get("status") != c["mac_verification"]:
                    raise SummaryError(f"{cid}: evidence status {rec.get('status')!r} differs from "
                                       f"config status {c['mac_verification']!r}")
                ev_rows = []
                for e in rec["evidence"]:
                    full = dict(rows_by_line.get(e["line"], {}), **e)
                    ev_rows.append(full)
                phone = [{"script_line": r["line"], "side_annotation": r["side"]}
                         for r in rec["phone_side_rows_for_this_pcap"]]
            else:   # captures outside the main config (remote holdout): official rows only
                ev_rows = [r for r in rows if r.get("dataset_pcap") == pcap and r["role"] == "device"]
                phone = []
            for r in ev_rows:
                r["_frames"] = frames.get(r["line"])
            _check(cid, c["mac_verification"], bool(c["mac_verified"]), ev_rows, pcap,
                   macs.get(pcap) if check_mapping else None)
            out.append({
                "capture_id": cid, "device": pcap.split("/")[3], "scenario": pcap.split("/")[1],
                "used_in_configs": [p.name for p, cf in public
                                    if any(x["pcap"] == pcap for x in cf["captures"])],
                "accepted_mac_verified": bool(c["mac_verified"]),
                "verification_status": c["mac_verification"],
                "official_device_side_evidence": [_evidence_row(r, frames) for r in ev_rows],
                "phone_side_only_rows": phone,
            })
    summary = {
        "description": ("Redacted public summary of device-MAC verification. Full evidence "
                        "(MAC/IP bindings) is private under the PingPong data-sharing agreement "
                        "and reproducible with verify_device_macs.py."),
        "official_source": {k: ev["source"][k] for k in ("repo", "file", "sha256")},
        "official_commit": ev["source"]["commit"],
        "method": ("official device-side DEVICE_IP for a pcap -> MAC carrying that IP inside the "
                   "same pcap; binding_share = fraction of frames with that IP using the single "
                   "bound MAC"),
        "counts": {
            "captures": len(out),
            "accepted": sum(r["accepted_mac_verified"] for r in out),
            "by_status": {s: sum(r["verification_status"] == s for r in out)
                          for s in sorted({r["verification_status"] for r in out})},
        },
        "captures": out,
    }
    assert_publishable(json.dumps(summary, indent=1),
                       private_identifiers(REPO) if known_identifiers is None else known_identifiers)
    return summary


def assert_publishable(text: str, known: set[str]) -> None:
    hits = find_identifiers(text, known)
    if hits:
        raise SummaryError(f"refusing to write: identifier-shaped content found {sorted(hits)}")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--private-json", type=Path,
                    default=REPO / "07_Documentation/validation/private/mac_verification.json")
    ap.add_argument("--out", type=Path, default=REPO / "07_Documentation/validation/mac_verification_summary.json")
    args = ap.parse_args(argv)
    s = build(args.private_json, PIPELINE_CONFIGS)
    args.out.write_text(json.dumps(s, indent=1), encoding="utf-8")
    print(f"wrote {args.out}: {s['counts']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
