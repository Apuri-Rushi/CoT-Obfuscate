"""Preprocessing: raw PingPong captures -> labelled, split, feature-ready traffic windows.

Pipeline per configured capture (see 05_Experiments/configs/traffic_config.yaml):

1. Parse the pcap, keeping only frames to/from the configured device MAC.
2. Assign direction (+1 device->network, -1 network->device), optionally drop non-IP
   frames and frames whose peer is a LAN address, sort by time.
3. Convert event timestamps (local time) to UTC.
4. Cut one *event window* ``[t_e - pre, t_e + post)`` per event and, optionally, one
   *background window* of the same length centred between consecutive events
   (label ``no_scripted_event``). Windows that would overlap, or that extend beyond
   the capture's time range, are rejected / dropped and counted.
5. Extract fit-free features (feature_extractor).

Then across captures:

6. Assign splits (``temporal_blocked`` within each capture with guard bands, or
   ``by_scenario``). Randomly shuffled window-level splits are deliberately not offered:
   windows from the same capture session are temporally correlated.
7. Fit standardisers on the training split only.
8. Write ``windows.npz``, ``scalers.npz``, per-capture device traces and ``manifest.json``.

The pipeline is deterministic and uses no random numbers; ``seed`` is recorded in the
manifest for downstream components.
"""
from __future__ import annotations

import argparse
import hashlib
import ipaddress
import json
import platform
import re
import subprocess
import sys
import datetime as dt
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import yaml

from .dataset_loader import (
    CaptureInfo, discover_captures, ip_to_str, load_packets, mac_to_int,
    parse_event_timestamps,
)
from .feature_extractor import (
    SEQUENCE_CHANNELS, SUMMARY_FEATURE_NAMES, Window, sequence_features, summary_features,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
SPLITS = ("train", "val", "test")
EXCLUDED = "excluded"
BACKGROUND_LABEL = "no_scripted_event"


# =========================================================================== device trace
@dataclass(frozen=True)
class DeviceTrace:
    times: np.ndarray       # absolute UTC epoch seconds, sorted
    sizes: np.ndarray       # int64 bytes
    directions: np.ndarray  # int8, +1 outbound / -1 inbound
    stats: dict


def _is_lan(raw: bytes, version: int, cache: dict) -> bool:
    key = (raw, version)
    if key not in cache:
        ip = ipaddress.ip_address(ip_to_str(raw, version))
        cache[key] = ip.is_private or ip.is_link_local or ip.is_multicast
    return cache[key]


def device_trace(
    packets: np.ndarray, device_mac: str, *, size_field: str = "frame_len",
    include_non_ip: bool = False, exclude_lan_peers: bool = False,
) -> DeviceTrace:
    if size_field not in ("frame_len", "ip_len"):
        raise ValueError(f"size_field must be frame_len or ip_len, not {size_field!r}")
    if size_field == "ip_len" and include_non_ip:
        raise ValueError("ip_len is undefined for non-IP frames; set include_non_ip: false")
    mac = mac_to_int(device_mac)
    out = packets["src_mac"] == mac
    inn = packets["dst_mac"] == mac
    stats = {"frames_matching_mac": int((out | inn).sum()),
             "dropped_self_addressed": int((out & inn).sum())}
    keep = (out ^ inn)
    if not include_non_ip:
        stats["dropped_non_ip"] = int((keep & (packets["ip_version"] == 0)).sum())
        keep &= packets["ip_version"] > 0
    if exclude_lan_peers:
        cache: dict = {}
        peer_ip = np.where(out, packets["dst_ip"], packets["src_ip"])
        lan = np.array([
            k and v > 0 and _is_lan(ip, int(v), cache)
            for k, ip, v in zip(keep, peer_ip, packets["ip_version"])
        ], dtype=bool)
        stats["dropped_lan_peer"] = int(lan.sum())
        keep &= ~lan
    sel = packets[keep]
    dirs = np.where(out[keep], 1, -1).astype("i1")
    order = np.argsort(sel["ts"], kind="stable")
    stats["reordered_by_time"] = int(np.any(order != np.arange(len(order))))
    stats["device_packets"] = int(len(sel))
    return DeviceTrace(
        times=sel["ts"][order].astype("f8"),
        sizes=sel[size_field][order].astype("i8"),
        directions=dirs[order],
        stats=stats,
    )


# =========================================================================== windows
def check_event_spacing(events: np.ndarray, pre: float, post: float) -> None:
    if pre < 0 or post <= 0:
        raise ValueError("pre_event_s must be >= 0 and post_event_s > 0")
    if events.size > 1 and np.any(events[1:] - pre < events[:-1] + post):
        raise ValueError("event windows overlap; reduce pre_event_s/post_event_s")


def background_anchors(events: np.ndarray, pre: float, post: float) -> np.ndarray:
    """Anchors midway between consecutive events. The background window
    ``[mid - pre, mid + post)`` must not overlap either neighbouring event window."""
    if events.size < 2:
        return np.zeros(0)
    mids = (events[:-1] + events[1:]) / 2.0
    ok = (mids - pre >= events[:-1] + post) & (mids + post <= events[1:] - pre)
    if not ok.all():
        raise ValueError("background windows would overlap event windows")
    return mids


def cut_window(trace: DeviceTrace, start: float, end: float) -> Window:
    """Packets with ``start <= t < end``; times re-based to the window start."""
    i0 = np.searchsorted(trace.times, start, side="left")
    i1 = np.searchsorted(trace.times, end, side="left")
    return Window(times=trace.times[i0:i1] - start, sizes=trace.sizes[i0:i1],
                  directions=trace.directions[i0:i1], duration=end - start)


# =========================================================================== splits
def temporal_split(positions: np.ndarray, n_events: int,
                   fractions: tuple[float, float, float], guard: int) -> np.ndarray:
    """Blocked split by position in time within one capture.

    Event *i* has position ``i``; the background window after event *i* has ``i + 0.5``.
    With cut points ``c1 = round(f_train*n)``, ``c2 = round((f_train+f_val)*n)``:
    train ``p < c1-guard``; val ``c1 <= p < c2-guard``; test ``p >= c2``; the guard bands
    ``[c-guard, c)`` are labelled ``excluded`` so no two windows in different splits are
    adjacent in time.
    """
    f = np.asarray(fractions, dtype="f8")
    if f.shape != (3,) or np.any(f <= 0) or not np.isclose(f.sum(), 1.0):
        raise ValueError("fractions must be three positive numbers summing to 1")
    if guard < 0:
        raise ValueError("guard must be >= 0")
    c1 = int(round(f[0] * n_events))
    c2 = int(round((f[0] + f[1]) * n_events))
    if not (guard < c1 and c1 + guard < c2 < n_events):
        raise ValueError("split fractions/guard leave an empty split")
    p = np.asarray(positions, dtype="f8")
    out = np.full(p.shape, EXCLUDED, dtype="<U8")
    out[p < c1 - guard] = "train"
    out[(p >= c1) & (p < c2 - guard)] = "val"
    out[p >= c2] = "test"
    return out


def scenario_split(scenarios: np.ndarray, mapping: dict[str, str]) -> np.ndarray:
    bad = set(mapping.values()) - set(SPLITS)
    if bad:
        raise ValueError(f"unknown split names in by_scenario mapping: {bad}")
    return np.array([mapping.get(s, EXCLUDED) for s in scenarios], dtype="<U8")


# =========================================================================== scaling
def fit_standardizer(x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Column mean/std of ``x`` (rows = samples). Zero std is replaced by 1."""
    if x.ndim != 2 or x.shape[0] == 0:
        raise ValueError("need a non-empty 2-D array to fit a standardizer")
    mean = x.mean(axis=0)
    std = x.std(axis=0)
    std = np.where(std > 0, std, 1.0)
    return mean.astype("f8"), std.astype("f8")


def apply_standardizer(x: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return ((x - mean) / std).astype(x.dtype if x.dtype.kind == "f" else "f8")


# =========================================================================== config / io
# Capture fields that hold dataset-derived addresses. They live only in the git-ignored
# private mapping file (PingPong AUA; 07_Documentation/validation/publication_privacy_audit.md).
PRIVATE_CAPTURE_KEYS = ("device_mac", "mac_official_evidence")
PRIVATE_CONFIG_DIR = Path("05_Experiments/configs/private")
# Public-only field: redacted copy of mac_official_evidence (no MAC/IP), for readers.
PUBLIC_ONLY_CAPTURE_KEYS = ("mac_official_evidence_public",)
# Key order of a merged capture entry (identical to the pre-separation configs).
_CAPTURE_KEY_ORDER = ("pcap", "device_mac", "mac_verified", "mac_verification",
                      "mac_official_evidence", "mac_evidence")


class PrivateMappingError(RuntimeError):
    """The private device-mapping file is missing, incomplete or inconsistent."""


class _UniqueKeyLoader(yaml.SafeLoader):
    """SafeLoader that rejects duplicate mapping keys (PyYAML silently keeps the last)."""

    def construct_mapping(self, node, deep=False):
        seen = set()
        for key_node, _ in node.value:
            key = self.construct_object(key_node, deep=deep)
            if key in seen:
                raise PrivateMappingError(
                    f"duplicate key {key!r} at line {key_node.start_mark.line + 1}")
            seen.add(key)
        return super().construct_mapping(node, deep=deep)


def load_yaml_unique(text: str):
    """Parse YAML, rejecting duplicate keys at any nesting level."""
    return yaml.load(text, Loader=_UniqueKeyLoader)  # noqa: S506 - SafeLoader subclass


def resolve_private_mapping_path(ref: str | Path, base: Path = REPO_ROOT) -> Path:
    """Resolve ``private_mappings`` and require it to lie inside
    ``<base>/05_Experiments/configs/private/`` (git-ignored). Relative paths are resolved
    against ``base``, never against the current working directory."""
    if not isinstance(ref, (str, Path)) or not str(ref).strip():
        raise PrivateMappingError(f"'private_mappings' must be a non-empty path, got {ref!r}")
    allowed = (Path(base) / PRIVATE_CONFIG_DIR).resolve()
    path = _resolve(ref, Path(base)).resolve()
    if allowed not in path.parents:
        raise PrivateMappingError(
            f"private_mappings must resolve inside {allowed}; got {path}")
    return path


def _read_private_mappings(path: Path) -> dict:
    if not path.is_file():
        raise PrivateMappingError(
            f"private device-mapping file not found: {path}\n"
            "It is git-ignored by design (PingPong data-sharing agreement). Recreate it from "
            "your local copy, or generate a draft with "
            "`04_Implementation/validation/verify_device_macs.py --bootstrap`, review it and "
            "promote it manually; see 07_Documentation/reproducibility.md.")
    try:
        data = load_yaml_unique(path.read_text(encoding="utf-8"))
    except yaml.YAMLError as e:
        raise PrivateMappingError(f"{path}: invalid YAML ({e.__class__.__name__})") from None
    if not isinstance(data, dict):
        raise PrivateMappingError(f"{path}: top level must be a mapping with key 'mappings'")
    if data.get("draft"):
        raise PrivateMappingError(
            f"{path} is a bootstrap DRAFT. Review every candidate and promote it manually "
            "before use (see reproducibility.md); drafts are never loaded.")
    mappings = data.get("mappings")
    if not isinstance(mappings, dict) or not mappings:
        raise PrivateMappingError(f"{path}: 'mappings' must be a non-empty mapping")
    for pcap, entry in mappings.items():
        if not isinstance(pcap, str):
            raise PrivateMappingError(f"{path}: mapping key {pcap!r} is not a pcap path")
        if not isinstance(entry, dict):
            raise PrivateMappingError(f"{path}: entry for {pcap} must be a mapping")
        absent = [k for k in PRIVATE_CAPTURE_KEYS
                  if not isinstance(entry.get(k), str) or not entry.get(k).strip()]
        if absent:
            raise PrivateMappingError(
                f"{path}: entry for {pcap} lacks non-empty string field(s) {absent} "
                "(quote MAC addresses: unquoted digit-only MACs are parsed as numbers)")
        try:
            mac_to_int(entry["device_mac"])
        except ValueError:
            raise PrivateMappingError(f"{path}: entry for {pcap} has an invalid device_mac") from None
    return mappings


def merge_private_mappings(cfg: dict, base: Path = REPO_ROOT, *,
                           allow_inline_for_tests: bool = False) -> dict:
    """Merge ``cfg['private_mappings']`` (capture pcap -> device_mac, mac_official_evidence)
    into the public capture list. Fails loudly; never substitutes or invents a mapping.

    * The pointer is mandatory. ``allow_inline_for_tests=True`` is an explicit test-only
      escape hatch for synthetic configs that carry ``device_mac`` inline; it is never used by
      the pipeline entry points (``load_config``).
    * Public configs must not contain private fields; the public redacted evidence must equal
      the redaction of the private evidence (stale or edited public copies are rejected) and
      is dropped from the merged entry, so it can never override private evidence.
    * Capture order and the pre-separation key order are preserved.
    """
    from .privacy import redact

    caps = cfg.get("captures")
    if not isinstance(caps, list) or not all(isinstance(c, dict) and isinstance(c.get("pcap"), str)
                                             for c in caps):
        raise PrivateMappingError("'captures' must be a list of mappings with a 'pcap' path")
    pcaps = [c["pcap"] for c in caps]
    dupes = sorted({p for p in pcaps if pcaps.count(p) > 1})
    if dupes:
        raise PrivateMappingError(f"capture listed more than once: {dupes}")
    leaked = [c["pcap"] for c in caps if any(k in c for k in PRIVATE_CAPTURE_KEYS)]
    ref = cfg.get("private_mappings")
    if ref is None:
        if not allow_inline_for_tests:
            raise PrivateMappingError(
                "config has no 'private_mappings' pointer. Pipeline configs must keep device "
                "MACs and full evidence in the git-ignored private mapping file"
                + (f"; inline private fields found in {len(leaked)} capture(s)" if leaked else ""))
        missing = [c["pcap"] for c in caps if not isinstance(c.get("device_mac"), str)]
        if missing:
            raise PrivateMappingError(f"test-only inline config lacks device_mac for {missing}")
        for c in caps:
            mac_to_int(c["device_mac"])
        return cfg
    if leaked:
        raise PrivateMappingError(
            f"public config must not contain {PRIVATE_CAPTURE_KEYS}; found in {len(leaked)} "
            f"capture(s), e.g. {leaked[0]}. Move them to the private mapping file.")
    path = resolve_private_mapping_path(ref, base)
    private = _read_private_mappings(path)
    missing = [p for p in pcaps if p not in private]
    if missing:
        raise PrivateMappingError(
            f"{len(missing)} capture(s) have no entry in {path}: {missing}")
    merged = []
    for c in caps:
        p = private[c["pcap"]]
        public_ev = c.get("mac_official_evidence_public")
        if public_ev is not None and public_ev != redact(p["mac_official_evidence"]):
            raise PrivateMappingError(
                f"public evidence for {c['pcap']} does not match the redacted private evidence; "
                "regenerate the public field instead of editing it by hand")
        entry = {**{k: v for k, v in c.items() if k not in PUBLIC_ONLY_CAPTURE_KEYS},
                 **{k: p[k] for k in PRIVATE_CAPTURE_KEYS}}
        order = [k for k in _CAPTURE_KEY_ORDER if k in entry]
        merged.append({k: entry[k] for k in order + [k for k in entry if k not in order]})
    out = dict(cfg)
    out["captures"] = merged
    return out


REQUIRED_CONFIG_KEYS = ("seed", "dataset", "output_dir", "packets", "windows", "features",
                        "split", "captures")


def load_public_config(path: str | Path) -> dict:
    """Load a public pipeline config WITHOUT merging private mappings (used by the bootstrap
    workflow, which must run before any private mapping exists). Still rejects private fields."""
    cfg = load_yaml_unique(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: config must be a mapping")
    for key in REQUIRED_CONFIG_KEYS:
        if key not in cfg:
            raise KeyError(f"config missing required key {key!r}")
    if not cfg["captures"]:
        raise ValueError("config lists no captures")
    leaked = [c["pcap"] for c in cfg["captures"] if any(k in c for k in PRIVATE_CAPTURE_KEYS)]
    if leaked:
        raise PrivateMappingError(f"public config contains private fields in {leaked[:3]}")
    return cfg


def load_config(path: str | Path, base: Path = REPO_ROOT) -> dict:
    """Load a public pipeline config and merge its private device mappings."""
    cfg = load_yaml_unique(Path(path).read_text(encoding="utf-8"))
    if not isinstance(cfg, dict):
        raise ValueError(f"{path}: config must be a mapping")
    for key in REQUIRED_CONFIG_KEYS:
        if key not in cfg:
            raise KeyError(f"config missing required key {key!r}")
    if not cfg["captures"]:
        raise ValueError("config lists no captures")
    return merge_private_mappings(cfg, base)


def _resolve(p: str | Path, base: Path) -> Path:
    p = Path(p)
    return p if p.is_absolute() else (base / p)


def sha256_file(path: Path, chunk: int = 1 << 23) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        while block := f.read(chunk):
            h.update(block)
    return h.hexdigest()


def _git_state(repo: Path) -> dict:
    try:
        head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"],
                              capture_output=True, text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(repo), "status", "--porcelain"],
                               capture_output=True, text=True, check=True).stdout.strip()
        return {"commit": head, "dirty": bool(dirty)}
    except (OSError, subprocess.CalledProcessError):
        return {"commit": None, "dirty": None}


def _safe_name(capture_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "__", capture_id)


# =========================================================================== build
def build_dataset(cfg: dict, base: Path = REPO_ROOT) -> dict[str, Any]:
    """Run the pipeline in memory. Returns arrays, scalers, traces and manifest data."""
    ds = cfg["dataset"]
    root = _resolve(ds["root"], base)
    tz = ds["timezone"]
    pk, wn, ft, sp = cfg["packets"], cfg["windows"], cfg["features"], cfg["split"]
    pre, post = float(wn["pre_event_s"]), float(wn["post_event_s"])
    seq_len = int(ft["sequence_length"])

    index = {c.relative_pcap: c for c in discover_captures(root)}
    rows: dict[str, list] = {k: [] for k in (
        "summary", "sequence", "mask", "truncated", "device", "event_type", "scenario",
        "setting", "interface", "capture_id", "kind", "position", "anchor_ts",
        "device_mac", "mac_verified", "mac_verification")}
    traces: dict[str, DeviceTrace] = {}
    capture_records = []
    n_events_per_capture: dict[str, int] = {}

    for entry in cfg["captures"]:
        rel = entry["pcap"]
        if rel not in index:
            raise FileNotFoundError(f"configured capture not found under {root}: {rel}")
        cap: CaptureInfo = index[rel]
        if cap.timestamps_path is None:
            raise FileNotFoundError(f"no timestamps file for {rel}")
        mac = entry["device_mac"]
        packets, summ = load_packets(cap.pcap_path, macs=[mac])
        events = parse_event_timestamps(cap.timestamps_path, tz)
        check_event_spacing(events, pre, post)
        trace = device_trace(packets, mac, size_field=pk["size_field"],
                             include_non_ip=pk["include_non_ip"],
                             exclude_lan_peers=pk["exclude_lan_peers"])
        traces[cap.capture_id] = trace
        n_events_per_capture[cap.capture_id] = len(events)

        anchors = [(float(t), "event", float(i), cap.event_type) for i, t in enumerate(events)]
        if wn["background_windows"]:
            anchors += [(float(t), "background", i + 0.5, BACKGROUND_LABEL)
                        for i, t in enumerate(background_anchors(events, pre, post))]
        anchors.sort(key=lambda a: a[2])

        dropped_outside = empty = truncated = 0
        for t, kind, pos, label in anchors:
            start, end = t - pre, t + post
            if summ.first_ts is None or start < summ.first_ts or end > summ.last_ts:
                dropped_outside += 1
                continue
            w = cut_window(trace, start, end)
            seq, mask, trunc = sequence_features(w, seq_len)
            empty += int(len(w.times) == 0)
            truncated += int(trunc > 0)
            for k, v in (("summary", summary_features(w)), ("sequence", seq),
                         ("mask", mask), ("truncated", trunc), ("device", cap.device),
                         ("event_type", label), ("scenario", cap.scenario),
                         ("setting", cap.setting), ("interface", cap.interface),
                         ("capture_id", cap.capture_id), ("kind", kind),
                         ("position", pos), ("anchor_ts", t), ("device_mac", mac.lower()),
                         ("mac_verified", bool(entry.get("mac_verified", False))),
                         ("mac_verification", str(entry.get("mac_verification", "unverified")))):
                rows[k].append(v)

        capture_records.append({
            "capture_id": cap.capture_id, "pcap": rel,
            "timestamps": cap.timestamps_path.relative_to(root).as_posix(),
            "device": cap.device, "event_type": cap.event_type,
            "device_mac": mac.lower(), "mac_verified": bool(entry.get("mac_verified", False)),
            "mac_evidence": entry.get("mac_evidence", ""),
            "mac_verification": str(entry.get("mac_verification", "unverified")),
            "mac_official_evidence": entry.get("mac_official_evidence", ""),
            "pcap_records": summ.n_records, "pcap_out_of_order_records": summ.n_out_of_order,
            "capture_start_utc": summ.first_ts, "capture_end_utc": summ.last_ts,
            "events": int(len(events)),
            "events_inside_capture": int(np.sum((events >= (summ.first_ts or 0)) &
                                                (events <= (summ.last_ts or 0)))),
            "windows_dropped_outside_capture": dropped_outside,
            "empty_windows": empty, "windows_with_truncated_sequence": truncated,
            **trace.stats,
        })

    if not rows["summary"]:
        raise ValueError("no windows were produced")
    arrays = {
        "summary_X": np.stack(rows["summary"]).astype("f8"),
        "sequence_X": np.stack(rows["sequence"]).astype("f4"),
        "sequence_mask": np.stack(rows["mask"]),
        "sequence_truncated": np.asarray(rows["truncated"], dtype="i8"),
        "position": np.asarray(rows["position"], dtype="f8"),
        "anchor_ts": np.asarray(rows["anchor_ts"], dtype="f8"),
        "mac_verified": np.asarray(rows["mac_verified"], dtype=bool),
    }
    for k in ("device", "event_type", "scenario", "setting", "interface", "capture_id",
              "kind", "device_mac", "mac_verification"):
        arrays[k] = np.asarray(rows[k], dtype=str)

    # ---- splits
    if sp["strategy"] == "temporal_blocked":
        split = np.full(len(arrays["position"]), EXCLUDED, dtype="<U8")
        for cid in np.unique(arrays["capture_id"]):
            m = arrays["capture_id"] == cid
            split[m] = temporal_split(arrays["position"][m], n_events_per_capture[cid],
                                      tuple(sp["fractions"]), int(sp["guard_events"]))
    elif sp["strategy"] == "by_scenario":
        split = scenario_split(arrays["scenario"], sp["by_scenario"])
    else:
        raise ValueError(f"unknown split strategy {sp['strategy']!r}")
    arrays["split"] = split
    train = split == "train"
    if not train.any():
        raise ValueError("training split is empty")

    # ---- scalers: fitted on training rows only
    s_mean, s_std = fit_standardizer(arrays["summary_X"][train])
    seq_train = arrays["sequence_X"][train][arrays["sequence_mask"][train]]
    q_mean, q_std = fit_standardizer(seq_train.astype("f8"))
    scalers = {"summary_mean": s_mean, "summary_std": s_std,
               "sequence_mean": q_mean, "sequence_std": q_std}

    counts = {}
    for s in (*SPLITS, EXCLUDED):
        m = split == s
        labels, n = np.unique(arrays["device"][m] + "|" + arrays["event_type"][m],
                              return_counts=True)
        counts[s] = {"windows": int(m.sum()),
                     "by_device_event": {str(l): int(c) for l, c in zip(labels, n)}}
    return {"arrays": arrays, "scalers": scalers, "traces": traces,
            "captures": capture_records, "counts": counts, "root": root}


def write_outputs(result: dict, cfg: dict, config_path: Path | None, out_dir: Path,
                  overwrite: bool = False, base: Path = REPO_ROOT) -> Path:
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(f"{out_dir} is not empty; pass --overwrite to replace it")
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_dir / "windows.npz", **result["arrays"])
    np.savez(out_dir / "scalers.npz", **result["scalers"])
    tdir = out_dir / "device_traces"
    tdir.mkdir(exist_ok=True)
    for cid, tr in result["traces"].items():
        np.savez_compressed(tdir / f"{_safe_name(cid)}.npz", times=tr.times,
                            sizes=tr.sizes, directions=tr.directions)

    raw_files = []
    for rec in result["captures"]:
        for rel in (rec["pcap"], rec["timestamps"]):
            p = result["root"] / rel
            st = p.stat()
            raw_files.append({"path": rel, "bytes": st.st_size,
                              "sha256": sha256_file(p) if cfg["dataset"].get("hash_raw_files")
                              else None})
    manifest = {
        "created_utc": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
        "config_path": str(config_path) if config_path else None,
        "config": cfg,
        "seed": cfg["seed"],
        "randomness": "none: the pipeline is deterministic; seed recorded for downstream use",
        "environment": {"python": sys.version.split()[0], "numpy": np.__version__,
                        "pyyaml": yaml.__version__, "platform": platform.platform()},
        "git": _git_state(base),
        "summary_feature_names": list(SUMMARY_FEATURE_NAMES),
        "sequence_channels": list(SEQUENCE_CHANNELS),
        "split_counts": result["counts"],
        "captures": result["captures"],
        "raw_files": raw_files,
        "warnings": [
            f"device MAC for {r['capture_id']} is not verified from an authoritative source"
            for r in result["captures"] if not r["mac_verified"]
        ],
    }
    with open(out_dir / "manifest.json", "w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2, default=float)
    return out_dir


def load_processed(out_dir: str | Path, standardize: bool = True) -> dict[str, np.ndarray]:
    """Load ``windows.npz``; optionally add ``*_std`` arrays using the train-fit scalers."""
    out_dir = Path(out_dir)
    data = dict(np.load(out_dir / "windows.npz", allow_pickle=False))
    if standardize:
        sc = np.load(out_dir / "scalers.npz", allow_pickle=False)
        data["summary_X_std"] = apply_standardizer(data["summary_X"], sc["summary_mean"],
                                                   sc["summary_std"])
        seq = apply_standardizer(data["sequence_X"], sc["sequence_mean"].astype("f4"),
                                 sc["sequence_std"].astype("f4"))
        data["sequence_X_std"] = np.where(data["sequence_mask"][..., None], seq, 0.0
                                          ).astype("f4")
    return data


# =========================================================================== CLI
def inventory(root: Path, timezone: str) -> list[dict]:
    """List every discovered capture with its event count (no pcap parsing)."""
    out = []
    for c in discover_captures(root):
        n = None
        if c.timestamps_path is not None:
            n = int(len(parse_event_timestamps(c.timestamps_path, timezone)))
        out.append({"capture_id": c.capture_id, "pcap": c.relative_pcap,
                    "event_type": c.event_type, "interface": c.interface,
                    "bytes": c.pcap_path.stat().st_size, "events": n})
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="CoT-Obfuscate traffic preprocessing")
    ap.add_argument("--config", default=str(REPO_ROOT / "05_Experiments/configs/traffic_config.yaml"))
    ap.add_argument("--overwrite", action="store_true",
                    help="replace an existing non-empty output directory")
    ap.add_argument("--inventory", action="store_true",
                    help="list discovered captures and exit")
    args = ap.parse_args(argv)
    cfg_path = Path(args.config)
    cfg = load_config(cfg_path)
    if args.inventory:
        for row in inventory(_resolve(cfg["dataset"]["root"], REPO_ROOT),
                             cfg["dataset"]["timezone"]):
            print(json.dumps(row))
        return 0
    result = build_dataset(cfg)
    out = write_outputs(result, cfg, cfg_path, _resolve(cfg["output_dir"], REPO_ROOT),
                        overwrite=args.overwrite)
    print(f"wrote {out}")
    for s, c in result["counts"].items():
        print(f"  {s:9s} {c['windows']:6d} windows")
    unverified = sum(not r["mac_verified"] for r in result["captures"])
    if unverified:
        print(f"  WARNING: {unverified} capture(s) use unverified device MACs (see manifest)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
