"""Shared fixtures. All packet data here is synthetic and exists only to test code paths;
it is never mixed with, or presented as, real dataset content."""
from __future__ import annotations

import struct
from pathlib import Path

import pytest

REPO_ROOT = Path(__file__).resolve().parents[1]
PINGPONG_ROOT = REPO_ROOT / "02_Datasets" / "raw" / "PingPong"

DEV_MAC = "aa:bb:cc:00:00:01"
GW_MAC = "aa:bb:cc:00:00:fe"
OTHER_MAC = "aa:bb:cc:00:00:02"


def mac_bytes(mac: str) -> bytes:
    return bytes(int(x, 16) for x in mac.split(":"))


def eth_ipv4(src_mac, dst_mac, src_ip, dst_ip, proto=6, sport=1234, dport=443,
             payload=0, vlan=False) -> bytes:
    l4 = struct.pack(">HH", sport, dport) + b"\0" * 16 if proto in (6, 17) else b""
    body = l4 + b"\0" * payload
    total = 20 + len(body)
    ip = struct.pack(">BBHHHBBH4s4s", 0x45, 0, total, 0, 0, 64, proto, 0,
                     bytes(map(int, src_ip.split("."))), bytes(map(int, dst_ip.split("."))))
    eth = mac_bytes(dst_mac) + mac_bytes(src_mac)
    if vlan:
        eth += struct.pack(">HH", 0x8100, 7)
    return eth + struct.pack(">H", 0x0800) + ip + body


def eth_ipv6(src_mac, dst_mac, payload=10, proto=17, sport=5353, dport=5353) -> bytes:
    l4 = struct.pack(">HH", sport, dport) + b"\0" * 4
    body = l4 + b"\0" * payload
    ip = struct.pack(">IHBB", 6 << 28, len(body), proto, 64) + bytes(16) + bytes(16)
    return mac_bytes(dst_mac) + mac_bytes(src_mac) + struct.pack(">H", 0x86DD) + ip + body


def eth_arp(src_mac) -> bytes:
    return b"\xff" * 6 + mac_bytes(src_mac) + struct.pack(">H", 0x0806) + b"\0" * 28


def write_pcap(path: Path, records, *, magic=b"\xd4\xc3\xb2\xa1", linktype=1,
               nanos=False) -> Path:
    """records: iterable of (timestamp_s, frame_bytes[, orig_len])."""
    endian = "<" if magic in (b"\xd4\xc3\xb2\xa1", b"\x4d\x3c\xb2\xa1") else ">"
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(magic + struct.pack(endian + "HHiIII", 2, 4, 0, 0, 262144, linktype))
        for rec in records:
            ts, data = rec[0], rec[1]
            orig = rec[2] if len(rec) > 2 else len(data)
            sec = int(ts)
            frac = round((ts - sec) * (1e9 if nanos else 1e6))
            f.write(struct.pack(endian + "IIII", sec, frac, len(data), orig) + data)
    return path


def device_frame(direction: int, payload: int, *, lan_peer=False) -> bytes:
    peer = "192.168.1.50" if lan_peer else "93.184.216.34"
    if direction > 0:
        return eth_ipv4(DEV_MAC, GW_MAC, "192.168.1.10", peer, payload=payload)
    return eth_ipv4(GW_MAC, DEV_MAC, peer, "192.168.1.10", payload=payload)


def make_synthetic_dataset(root: Path, *, n_events: int = 20, start_local="11/08/2018 01:00:00 PM",
                           epoch_start: float = 1541710800.0, gap: float = 132.0) -> dict:
    """Create a minimal PingPong-like tree with one standalone device capture.

    ``epoch_start`` must equal ``start_local`` in America/Los_Angeles
    (2018-11-08 13:00:00 PST == 1541710800 UTC). Each event produces a burst of device
    packets; between events the device sends one keep-alive and an unrelated host chats.
    """
    import datetime as dt

    unit = root / "evaluation-datasets" / "local-phone" / "standalone" / "toy-plug"
    events = [epoch_start + i * gap for i in range(n_events)]
    t0 = dt.datetime.strptime(start_local, "%m/%d/%Y %I:%M:%S %p")
    lines = [(t0 + dt.timedelta(seconds=i * gap)).strftime("%m/%d/%Y %I:%M:%S %p")
             for i in range(n_events)]
    (unit / "timestamps").mkdir(parents=True)
    (unit / "timestamps" / "toy-plug-nov-8-2018.timestamps").write_text("\n".join(lines) + "\n")
    (unit / "timestamps" / "._toy-plug-nov-8-2018.timestamps").write_bytes(b"\0\x05\x16\x07junk")
    recs = [(epoch_start - 30.0, eth_ipv4(OTHER_MAC, GW_MAC, "192.168.1.20", "8.8.8.8"))]
    for i, e in enumerate(events):
        recs.append((e + 0.5, device_frame(+1, 100 + i)))
        recs.append((e + 0.7, device_frame(-1, 200)))
        recs.append((e + 2.0, device_frame(+1, 50)))
        recs.append((e + 3.0, eth_arp(DEV_MAC)))
        recs.append((e + 40.0, eth_ipv4(OTHER_MAC, GW_MAC, "192.168.1.20", "8.8.8.8")))
        recs.append((e + 66.0, device_frame(+1, 10)))
    recs.append((events[-1] + 90.0, eth_ipv4(OTHER_MAC, GW_MAC, "192.168.1.20", "8.8.8.8")))
    pcap = write_pcap(unit / "wlan1" / "toy-plug.wlan1.local.pcap", recs)
    (unit / "wlan1" / "._toy-plug.wlan1.local.pcap").write_bytes(b"\0\x05\x16\x07junk")
    (unit / "signatures").mkdir()
    return {"root": root, "events": events, "pcap": pcap, "unit": unit}


def synthetic_config(root: Path, out_dir: Path, **overrides) -> dict:
    cfg = {
        "seed": 42,
        "dataset": {"name": "synthetic", "root": str(root), "timezone": "America/Los_Angeles",
                    "hash_raw_files": True},
        "output_dir": str(out_dir),
        "packets": {"size_field": "frame_len", "include_non_ip": False,
                    "exclude_lan_peers": False},
        "windows": {"pre_event_s": 1.0, "post_event_s": 15.0, "background_windows": True},
        "features": {"sequence_length": 8},
        "split": {"strategy": "temporal_blocked", "fractions": [0.6, 0.2, 0.2],
                  "guard_events": 1},
        "captures": [{
            "pcap": "evaluation-datasets/local-phone/standalone/toy-plug/wlan1/toy-plug.wlan1.local.pcap",
            "device_mac": DEV_MAC, "mac_verified": True, "mac_evidence": "synthetic"}],
    }
    for k, v in overrides.items():
        cfg[k] = {**cfg[k], **v} if isinstance(v, dict) and isinstance(cfg.get(k), dict) else v
    return cfg


@pytest.fixture
def synthetic_dataset(tmp_path):
    return make_synthetic_dataset(tmp_path / "PingPong")
