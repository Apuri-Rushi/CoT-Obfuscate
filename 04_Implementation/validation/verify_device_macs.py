"""Verify device MACs against the official PingPong release configuration.

Evidence source: ``Code/Projects/PacketLevelSignatureExtractor/execute_signature_generation.sh``
from https://github.com/uci-plrg/pingpong (read as text, never executed). It assigns a
``DEVICE_IP`` to every pcap used for signature generation, annotated as device side or
phone side. It contains no MAC addresses, so verification is two-step:

    official DEVICE_IP for pcap P  --(IP->MAC binding observed inside P)-->  MAC

Two modes. Both write ONLY to git-ignored private locations (checked before writing).

1. Normal verification (default) — needs the accepted private mapping. Each configured MAC is
   reported as
       verified_same_capture   a device-side official IP for this very pcap binds to it
       verified_other_capture  no device-side IP for this pcap, but one for another capture
                               of the same device binds to the same MAC
       contradicted            a device-side official IP binds to another MAC
       unverified              no official device-side evidence
   Output: 07_Documentation/validation/private/mac_verification.json (+ bindings cache).

2. Bootstrap (``--bootstrap``) — for a fresh checkout WITHOUT the private mapping. Reads only
   the public configs and proposes, per capture, the MAC bound to the official device-side IP:
       candidate_same_capture   own pcap: exactly one bound MAC, binding share 1.0
       candidate_other_capture  no own device-side row; other captures of the same device
                                agree on exactly one bound MAC, each with share 1.0
       no_candidate             no device-side evidence, conflicting MACs or share < 1.0
   These criteria are the official-evidence criteria of mode 1, made stricter (single MAC,
   share 1.0) because no independently inferred MAC is available for comparison.
   Output: a DRAFT (``draft: true``; default
   05_Experiments/configs/private/device_mappings.draft.yaml). The pipeline loader refuses to
   load drafts. Candidates are never accepted automatically: the project owner reviews each
   one, writes the accepted entries into device_mappings.yaml and sets ``mac_verified`` in the
   public configs (see 07_Documentation/reproducibility.md).

Status vocabulary: candidate_* (bootstrap proposal) -> verified_* (mode 1 evidence matches the
mapping) -> accepted (``mac_verified: true``, set only by the project owner).

Phone-side IPs are identified from the script's own annotations and never used as device
evidence. Console output never prints MAC or IP values.

Usage:
    python 04_Implementation/validation/verify_device_macs.py <execute_signature_generation.sh> \
        [--official-commit <sha>]
    python 04_Implementation/validation/verify_device_macs.py <script.sh> --bootstrap \
        [--official-commit <sha>] [--draft-out <path>] [--overwrite]
"""
from __future__ import annotations

import argparse
import collections
import datetime as dt
import hashlib
import json
import re
import sys
from pathlib import Path

import yaml

HERE = Path(__file__).resolve()
sys.path.insert(0, str(HERE.parents[1]))
REPO = HERE.parents[2]

from traffic.dataset_loader import discover_captures, int_to_mac, iter_pcap  # noqa: E402
from traffic.preprocessing import (load_config, load_public_config,  # noqa: E402
                                   resolve_private_mapping_path)
from traffic.privacy import PrivacyError, check_private_output, redact  # noqa: E402

SAME_VENDOR = {"tplink-two-outlet-plug", "tplink-power-strip", "tplink-bulb-white", "tplink-camera"}
SIDE_RE = re.compile(r"^#\s*(DEVICE SIDE|PHONE SIDE|Phone Signature|Device Signature)\s*$", re.I)
COMMIT_RE = re.compile(r"^[0-9a-f]{40}$")
OFFICIAL_REPO = "https://github.com/uci-plrg/pingpong"
OFFICIAL_FILE = "Code/Projects/PacketLevelSignatureExtractor/execute_signature_generation.sh"
VALIDATION_PRIVATE_REL = Path("07_Documentation/validation/private")
CONFIG_PRIVATE_REL = Path("05_Experiments/configs/private")
DEFAULT_OUT = REPO / VALIDATION_PRIVATE_REL / "mac_verification.json"
DEFAULT_DRAFT = REPO / CONFIG_PRIVATE_REL / "device_mappings.draft.yaml"
PIPELINE_CONFIGS = [REPO / "05_Experiments/configs/traffic_config.yaml",
                    REPO / "05_Experiments/configs/traffic_config_remote_holdout.yaml"]
ACCEPTED_MAPPING_NAME = "device_mappings.yaml"
DRAFT_SUFFIX = ".draft.yaml"
CACHE_SUFFIX = ".bindings_cache.json"
# Existing private artifacts that a bootstrap draft must never replace (case-insensitive names).
PROTECTED_NAMES = {"device_mappings.yaml", "mac_verification.json",
                   "mac_verification.bindings_cache.json", "remote_holdout_mac_audit.md"}


def _inside(path: Path, directory: Path) -> bool:
    d = directory.resolve()
    return d in path.parents


def validate_verify_out(path: str | Path, repo: Path = REPO,
                        accepted_paths: set[Path] = frozenset()) -> tuple[Path, Path]:
    """Validate the normal-verification output and its bindings cache. Returns (out, cache).

    ``out`` must be a ``.json`` file inside 07_Documentation/validation/private/ (git-ignored),
    must not be a bindings cache, the accepted mapping or a draft. Nothing is read or written.
    """
    out = check_private_output(path, repo)
    if not _inside(out, repo / VALIDATION_PRIVATE_REL):
        raise PrivacyError(f"--out must be inside {VALIDATION_PRIVATE_REL.as_posix()}/: {out}")
    name = out.name.lower()
    if out.suffix.lower() != ".json" or name.endswith(CACHE_SUFFIX):
        raise PrivacyError(f"--out must be a .json evidence file (not a bindings cache): {out.name}")
    if (out in accepted_paths or name in (ACCEPTED_MAPPING_NAME, ) or name.endswith(DRAFT_SUFFIX)):
        raise PrivacyError(f"refusing to use the accepted mapping or a draft as --out: {out.name}")
    cache = check_private_output(out.with_suffix(CACHE_SUFFIX), repo)
    return out, cache


def validate_draft_out(path: str | Path, overwrite: bool, repo: Path = REPO,
                       accepted_paths: set[Path] = frozenset()) -> Path:
    """Validate a bootstrap draft path. Nothing is written.

    The draft must be ``*.draft.yaml`` inside 05_Experiments/configs/private/ (git-ignored),
    must not be a protected private artifact or the accepted mapping, and an existing file may
    be replaced only with ``overwrite=True`` and only if it is itself a draft (``draft: true``).
    """
    draft = check_private_output(path, repo)
    if not _inside(draft, repo / CONFIG_PRIVATE_REL):
        raise PrivacyError(f"--draft-out must be inside {CONFIG_PRIVATE_REL.as_posix()}/: {draft}")
    name = draft.name.lower()
    if name in PROTECTED_NAMES or draft in accepted_paths:
        raise PrivacyError(f"refusing to write a draft over a protected private file: {draft.name}")
    if not name.endswith(DRAFT_SUFFIX):
        raise PrivacyError(f"--draft-out must end with {DRAFT_SUFFIX}: {draft.name}")
    if draft.exists():
        if not overwrite:
            raise PrivacyError(f"{draft.name} exists; pass --overwrite to replace the draft")
        try:
            existing = yaml.safe_load(draft.read_text(encoding="utf-8"))
        except (yaml.YAMLError, UnicodeDecodeError):
            existing = None
        if not (isinstance(existing, dict) and existing.get("draft") is True):
            raise PrivacyError(f"refusing to overwrite {draft.name}: it is not a bootstrap draft")
    return draft


def parse_official(path: Path) -> list[dict]:
    rows, pcap, side, ts, notes = [], None, None, None, []
    for ln, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        s = line.strip()
        m = re.match(r'^INPUT_PCAP="\$SIGNATURES_BASE_DIR/(.+)"', s)
        if m:
            pcap, side, ts, notes = m.group(1), None, None, []
            continue
        if SIDE_RE.match(s):
            side = SIDE_RE.match(s).group(1).upper()
            continue
        if s.startswith("#") and not s.startswith(("#./", "# ===", "#set")) and pcap:
            notes.append(s.lstrip("# ").strip())
        m = re.match(r'^TIMESTAMP_FILE="\$SIGNATURES_BASE_DIR/(.+)"', s)
        if m:
            ts = m.group(1)
        m = re.match(r'^DEVICE_IP="(.+)"', s)
        if m:
            rows.append({"line": ln, "pcap": pcap, "timestamps": ts, "side": side,
                         "device_ip": m.group(1), "notes": list(notes)})
    # Only explicit phone annotations identify phone IPs. "Has LAN signature" notes describe
    # the signature (device<->phone LAN traffic), not whose IP DEVICE_IP is: the script
    # uses it both with the phone IP (wemo, tplink-bulb) and the device IP (tplink-plug).
    phone_ips = {r["device_ip"] for r in rows if (r["side"] or "").startswith("PHONE")}
    for r in rows:
        r["role"] = "phone_or_lan" if r["device_ip"] in phone_ips else "device"
    return rows


def dataset_scenario(row: dict) -> str:
    name = Path(row["pcap"]).name
    top = row["pcap"].split("/")[0]
    if ".remote." in name:
        return "remote-phone"
    if ".ifttt." in name:
        return "ifttt"
    if "retraining" in (row["timestamps"] or ""):
        return "public-dataset"
    if top in SAME_VENDOR:
        return "same-vendor"
    return "local-phone"


def ip_mac_binding(pcap: Path, ip: str) -> collections.Counter:
    target = bytes(int(x) for x in ip.split("."))
    c: collections.Counter = collections.Counter()
    for _, _, _, d in iter_pcap(pcap):
        off = 18 if d[12:14] == b"\x81\x00" else 14
        if d[off - 2:off] != b"\x08\x00" or len(d) < off + 20:
            continue
        if d[off + 12:off + 16] == target:
            c[int_to_mac(int.from_bytes(d[6:12], "big"))] += 1
        if d[off + 16:off + 20] == target:
            c[int_to_mac(int.from_bytes(d[0:6], "big"))] += 1
    return c


def load_cache(cache_file: Path) -> dict:
    cache: dict = {}
    if cache_file.exists():  # (pcap, ip) -> Counter; raw pcaps are immutable inputs
        for k, v in json.loads(cache_file.read_text(encoding="utf-8")).items():
            p, ip = k.split("|")
            cache[(p, ip)] = collections.Counter(v)
    return cache


def annotate_official(official: list[dict], root: Path, cache: dict) -> None:
    """Attach dataset pcap match and in-pcap IP->MAC binding to every official row (in place)."""
    caps = [c for c in discover_captures(root) if c.setting == "standalone"]
    by_key = collections.defaultdict(list)
    for c in caps:
        by_key[(c.scenario, c.pcap_path.name)].append(c)
    for r in official:
        matches = by_key.get((dataset_scenario(r), Path(r["pcap"]).name), [])
        r["dataset_pcap"] = matches[0].relative_pcap if len(matches) == 1 else None
        r["dataset_device"] = matches[0].device if len(matches) == 1 else None
        r["match"] = {0: "not_in_dataset", 1: "unique"}.get(len(matches), "ambiguous")
        if r["dataset_pcap"]:
            k = (r["dataset_pcap"], r["device_ip"])
            if k not in cache:
                cache[k] = ip_mac_binding(root / r["dataset_pcap"], r["device_ip"])
            b = cache[k]
            tot = sum(b.values())
            top = b.most_common(1)[0] if b else (None, 0)
            r["bound_mac"], r["bound_frames"] = top[0], top[1]
            r["bound_share"] = round(top[1] / tot, 4) if tot else None
            r["other_macs"] = dict(b.most_common()[1:4])


def classify(captures: list[dict], official: list[dict]) -> list[dict]:
    """Normal-mode verification of configured (merged) captures. Logic unchanged."""
    dev_rows = [r for r in official if r["role"] == "device" and r.get("bound_mac")]
    results = []
    for e in captures:
        rel, mac = e["pcap"], e["device_mac"].lower()
        device = Path(rel).parts[3]
        same = [r for r in dev_rows if r["dataset_pcap"] == rel]
        other = [r for r in dev_rows if r["dataset_device"] == device and r["dataset_pcap"] != rel]
        phone = [r for r in official if r["role"] == "phone_or_lan" and r.get("dataset_pcap") == rel]
        if same:
            status = ("verified_same_capture" if all(r["bound_mac"] == mac for r in same)
                      else "contradicted")
            ev = same
        elif any(r["bound_mac"] == mac for r in other):
            status, ev = "verified_other_capture", [r for r in other if r["bound_mac"] == mac]
        elif other:
            status, ev = "contradicted", other
        else:
            status, ev = "unverified", []
        results.append({
            "pcap": rel, "device": device, "inferred_mac": mac, "status": status,
            "official_mac": ev[0]["bound_mac"] if ev and status != "unverified" else None,
            "evidence": [{k: r.get(k) for k in ("line", "pcap", "side", "device_ip",
                                                 "dataset_pcap", "bound_mac", "bound_share",
                                                 "notes")} for r in ev],
            "phone_side_rows_for_this_pcap": [{"line": r["line"], "device_ip": r["device_ip"],
                                               "side": r["side"], "notes": r["notes"]}
                                              for r in phone],
        })
    return results


_TOKEN_RE = re.compile(r"<IP>|<MAC>")


def fill_public_evidence(template: str, ip_by_line: dict[int, str]) -> str | None:
    """Reconstruct the private evidence string from the public redacted template.

    Each ``<IP>`` placeholder is replaced by the official ``DEVICE_IP`` of the device-side
    script line whose number first follows it in the template (e.g. ``DEVICE_IP <IP> (line
    164; ...)`` -> line 164; ``public <IP> 1025`` -> line 1025). Returns None if any
    placeholder cannot be resolved from device-side rows, if the template contains a ``<MAC>``
    placeholder, or if the redaction of the result differs from the template. In those cases
    the reviewer must write the evidence by hand.
    """
    parts, pos = [], 0
    for m in _TOKEN_RE.finditer(template):
        if m.group() == "<MAC>":
            return None
        nxt = re.search(r"\d+", template[m.end():])
        ip = ip_by_line.get(int(nxt.group())) if nxt else None
        if ip is None:
            return None
        parts += [template[pos:m.start()], ip]
        pos = m.end()
    text = "".join(parts) + template[pos:]
    return text if redact(text) == template else None


def bootstrap_candidates(pcaps: list[str], official: list[dict],
                         public_evidence: dict[str, str] | None = None) -> tuple[dict, dict]:
    """Propose a MAC per capture from official device-side evidence only.

    Returns (candidates, rejected) keyed by pcap. Never marks anything verified/accepted.
    If ``public_evidence`` (pcap -> public ``mac_official_evidence_public``) is given, each
    candidate's ``mac_official_evidence`` is the reconstruction whose redaction equals the
    public text (``public_evidence_match: true``), so a reviewed candidate can be promoted
    verbatim. The bootstrap's own row-by-row evidence is kept in ``bootstrap_evidence``.
    """
    dev_rows = [r for r in official if r["role"] == "device" and r.get("bound_mac")]
    ip_by_line = {r["line"]: r["device_ip"] for r in official if r["role"] == "device"}
    cands, rejected = {}, {}
    for rel in pcaps:
        device = Path(rel).parts[3]
        same = [r for r in dev_rows if r["dataset_pcap"] == rel]
        other = [r for r in dev_rows if r["dataset_device"] == device and r["dataset_pcap"] != rel]
        rows, status = (same, "candidate_same_capture") if same else (other, "candidate_other_capture")
        if not rows:
            rejected[rel] = "no official device-side evidence"
            continue
        if any(r["bound_share"] != 1.0 for r in rows):
            rejected[rel] = "an official IP is bound to more than one MAC (share < 1.0)"
            continue
        macs = {r["bound_mac"] for r in rows}
        if len(macs) != 1:
            rejected[rel] = f"official evidence binds to {len(macs)} different MACs (conflict)"
            continue
        mac = macs.pop()
        raw = "; ".join(
            f"DEVICE_IP {r['device_ip']} (script line {r['line']}"
            + (f", {r['side']}" if r.get("side") else "")
            + ("" if r["dataset_pcap"] == rel else f", from {r['dataset_pcap']}") + ")"
            for r in rows)
        template = (public_evidence or {}).get(rel)
        filled = fill_public_evidence(template, ip_by_line) if template else None
        # The public template must cite at least one of the rows this candidate rests on.
        cited = {int(n) for n in re.findall(r"\d+", template or "")}
        if filled is not None and not cited & {r["line"] for r in rows}:
            filled = None
        cands[rel] = {
            "device_mac": mac,
            "mac_official_evidence": filled if filled is not None else raw,
            "public_evidence_match": filled is not None,
            "bootstrap_evidence": raw,
            "candidate_status": status,
            "binding_frames": sum(r["bound_frames"] for r in rows),
            "binding_share": 1.0,
            "review_status": "pending_manual_review",
        }
    return cands, rejected


def _source(script: Path, commit: str | None) -> dict:
    return {"repo": OFFICIAL_REPO, "file": OFFICIAL_FILE, "commit": commit,
            "sha256": hashlib.sha256(script.read_bytes()).hexdigest()}


def _accepted_paths(configs) -> set[Path]:
    """Accepted private mapping paths named by the public configs (public files only)."""
    out = set()
    for cp in configs:
        cfg = load_public_config(cp)
        if cfg.get("private_mappings"):
            out.add(resolve_private_mapping_path(cfg["private_mappings"], REPO))
    return out


def run_bootstrap(args, official: list[dict]) -> int:
    configs = args.config or PIPELINE_CONFIGS
    accepted_paths = _accepted_paths(set(configs) | set(PIPELINE_CONFIGS))
    # Validate every write target before reading any pcap or writing anything.
    draft = validate_draft_out(args.draft_out, args.overwrite, REPO, accepted_paths)
    _, cache_file = validate_verify_out(args.out, REPO, accepted_paths)
    pcaps, roots, public_evidence = [], set(), {}
    for cp in configs:
        cfg = load_public_config(cp)
        roots.add(cfg["dataset"]["root"])
        for c in cfg["captures"]:
            if c["pcap"] not in pcaps:
                pcaps.append(c["pcap"])
            if c.get("mac_official_evidence_public"):
                public_evidence.setdefault(c["pcap"], c["mac_official_evidence_public"])
    if len(roots) != 1:
        raise SystemExit(f"configs use different dataset roots: {sorted(roots)}")
    cache = load_cache(cache_file)
    annotate_official(official, REPO / roots.pop(), cache)
    cands, rejected = bootstrap_candidates(pcaps, official, public_evidence)
    doc = {
        "draft": True,
        "generated_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "official_source": _source(args.official_script, args.official_commit),
        "review_instructions": (
            "DRAFT — not loadable by the pipeline. Promote a candidate only after review: "
            "confirm the cited official lines are device side and the in-pcap binding is unique, "
            "then copy ONLY device_mac and mac_official_evidence (verbatim) into "
            "device_mappings.yaml. Entries with public_evidence_match: false need evidence "
            "written by hand so that its redaction equals the public config. Acceptance "
            "(mac_verified: true in the public config) is a separate project-owner decision; "
            "see 07_Documentation/reproducibility.md."),
        "mappings": cands,
        "no_candidate": rejected,
    }
    draft.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps({f"{p}|{ip}": dict(c) for (p, ip), c in cache.items()}),
                          encoding="utf-8")
    with open(draft, "w", encoding="utf-8", newline="\n") as f:
        f.write("# PRIVATE DRAFT — git-ignored; contains dataset-derived device addresses.\n")
        yaml.safe_dump(doc, f, sort_keys=False, width=200)
    counts = collections.Counter(c["candidate_status"] for c in cands.values())
    print(f"bootstrap draft written (private): {draft}")
    print(f"  captures: {len(pcaps)}  candidates: {dict(counts)}  no_candidate: {len(rejected)}")
    print(f"  evidence matching the public config: "
          f"{sum(c['public_evidence_match'] for c in cands.values())}/{len(cands)}")
    print("  nothing was accepted; manual review and promotion are required")
    return 0


def run_verify(args, official: list[dict]) -> int:
    if args.config and len(args.config) > 1:
        raise SystemExit("normal verification takes a single --config")
    # Validate output + cache before any private mapping, pcap or cache is read or written.
    cfg_path = args.config[0] if args.config else PIPELINE_CONFIGS[0]
    out, cache_file = validate_verify_out(args.out, REPO,
                                          _accepted_paths({cfg_path, *PIPELINE_CONFIGS}))
    cfg = load_config(cfg_path)
    cache = load_cache(cache_file)
    annotate_official(official, REPO / cfg["dataset"]["root"], cache)
    results = classify(cfg["captures"], official)
    out.parent.mkdir(parents=True, exist_ok=True)
    cache_file.write_text(json.dumps({f"{p}|{ip}": dict(c) for (p, ip), c in cache.items()}),
                          encoding="utf-8")
    payload = {"source": _source(args.official_script, args.official_commit),
               "configured_captures": results, "official_rows": official}
    out.write_text(json.dumps(payload, indent=1), encoding="utf-8")
    print(f"verification written (private): {out}")
    for r in results:   # no MAC/IP values on the console
        print(f'  {r["status"]:24s} {r["pcap"].split("/")[-1]}')
    print(f"  official rows: {len(official)} "
          f"(device {sum(r['role'] == 'device' for r in official)}, "
          f"matched to dataset {sum(bool(r.get('dataset_pcap')) for r in official)})")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("official_script", type=Path)
    ap.add_argument("--config", type=Path, action="append",
                    help="public pipeline config (repeatable in --bootstrap; default: main config "
                         "for verification, both pipeline configs for bootstrap)")
    # Full output contains dataset-derived MAC/IP mappings -> private, git-ignored location only.
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    ap.add_argument("--official-commit", default=None,
                    help="commit of uci-plrg/pingpong the script was taken from (recorded)")
    ap.add_argument("--bootstrap", action="store_true",
                    help="propose candidate mappings without a private mapping (writes a draft)")
    ap.add_argument("--draft-out", type=Path, default=DEFAULT_DRAFT)
    ap.add_argument("--overwrite", action="store_true", help="replace an existing draft")
    args = ap.parse_args(argv)
    if args.official_commit is not None and not COMMIT_RE.match(args.official_commit):
        raise SystemExit("--official-commit must be a 40-character lowercase hex SHA-1")
    official = parse_official(args.official_script)
    return run_bootstrap(args, official) if args.bootstrap else run_verify(args, official)


if __name__ == "__main__":
    raise SystemExit(main())
