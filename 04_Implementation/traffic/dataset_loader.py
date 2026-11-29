"""Read-only access to the PingPong dataset.

* ``discover_captures``      walks ``evaluation-datasets/`` and pairs each pcap with its
                             event-timestamp file.
* ``iter_pcap`` / ``load_packets``  parse classic libpcap files (Ethernet link type only).
* ``parse_event_timestamps`` converts the dataset's local-time event stamps to UTC epoch.

Raw files are only ever opened in binary/text *read* mode.

Facts about the dataset that this module relies on (verified by inspection, see
07_Documentation/dataset_report.md):
* pcaps are classic libpcap, little-endian, microsecond resolution, link type 1 (Ethernet);
* each ``*.timestamps`` file lists one event per line as ``MM/DD/YYYY HH:MM:SS AM|PM``
  with no timezone and no event-state (e.g. ON/OFF) label;
* macOS AppleDouble files (``._*``) are present and must be ignored.
"""
from __future__ import annotations

import datetime as dt
import struct
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator
from zoneinfo import ZoneInfo

import numpy as np

LINKTYPE_ETHERNET = 1
ETH_IPV4, ETH_IPV6, ETH_VLAN = 0x0800, 0x86DD, 0x8100
TIMESTAMP_FORMAT = "%m/%d/%Y %I:%M:%S %p"
NON_CAPTURE_DIRS = {"timestamps", "signatures", "analyses"}

# (byte order, seconds per fractional-timestamp unit) keyed by the 4 magic bytes on disk.
_PCAP_MAGIC = {
    b"\xd4\xc3\xb2\xa1": ("<", 1e-6),
    b"\xa1\xb2\xc3\xd4": (">", 1e-6),
    b"\x4d\x3c\xb2\xa1": ("<", 1e-9),
    b"\xa1\xb2\x3c\x4d": (">", 1e-9),
}

PACKET_DTYPE = np.dtype([
    ("ts", "f8"),          # capture time, seconds since Unix epoch (UTC)
    ("frame_len", "u4"),   # original on-wire frame length (pcap orig_len)
    ("cap_len", "u4"),     # bytes actually stored in the pcap
    ("src_mac", "u8"),
    ("dst_mac", "u8"),
    ("ethertype", "u2"),   # after stripping a single 802.1Q tag
    ("ip_version", "u1"),  # 4, 6, or 0 for non-IP frames
    ("ip_len", "u4"),      # IPv4 total length / IPv6 payload length + 40; 0 if non-IP
    ("proto", "u1"),       # IPv4 protocol / IPv6 next-header (extension headers not walked)
    ("src_ip", "S16"),     # raw address bytes (4 or 16); decode with ip_to_str
    ("dst_ip", "S16"),
    ("src_port", "u2"),    # TCP/UDP only, else 0
    ("dst_port", "u2"),
])


class PcapFormatError(ValueError):
    """Raised for files that are not classic Ethernet libpcap or are truncated."""


# --------------------------------------------------------------------------- helpers
def mac_to_int(mac: str) -> int:
    parts = mac.strip().lower().split(":")
    if len(parts) != 6 or not all(len(p) == 2 for p in parts):
        raise ValueError(f"invalid MAC address: {mac!r}")
    return int("".join(parts), 16)


def int_to_mac(value: int) -> str:
    return ":".join(f"{b:02x}" for b in int(value).to_bytes(6, "big"))


def ip_to_str(raw: bytes, version: int) -> str:
    """Decode an ``S16`` IP field. NumPy strips trailing NULs, so re-pad first."""
    import ipaddress

    if version == 4:
        return str(ipaddress.IPv4Address(raw.ljust(4, b"\0")[:4]))
    if version == 6:
        return str(ipaddress.IPv6Address(raw.ljust(16, b"\0")[:16]))
    return ""


# --------------------------------------------------------------------------- pcap
def iter_pcap(path: str | Path) -> Iterator[tuple[float, int, int, bytes]]:
    """Yield ``(timestamp_s, cap_len, orig_len, frame_bytes)`` for each record."""
    path = Path(path)
    with open(path, "rb") as f:
        header = f.read(24)
        if len(header) < 24:
            raise PcapFormatError(f"{path}: file shorter than pcap global header")
        try:
            endian, scale = _PCAP_MAGIC[header[:4]]
        except KeyError:
            raise PcapFormatError(
                f"{path}: unsupported magic {header[:4].hex()} (pcapng is not supported)"
            ) from None
        linktype = struct.unpack(endian + "I", header[20:24])[0] & 0x0FFFFFFF
        if linktype != LINKTYPE_ETHERNET:
            raise PcapFormatError(f"{path}: link type {linktype} is not Ethernet (1)")
        record = struct.Struct(endian + "IIII")
        index = 0
        while True:
            rh = f.read(16)
            if not rh:
                return
            if len(rh) < 16:
                raise PcapFormatError(f"{path}: truncated record header at record {index}")
            sec, frac, incl, orig = record.unpack(rh)
            data = f.read(incl)
            if len(data) < incl:
                raise PcapFormatError(f"{path}: truncated record body at record {index}")
            yield sec + frac * scale, incl, orig, data
            index += 1


def _parse_frame(ts: float, incl: int, orig: int, d: bytes) -> tuple:
    n = len(d)
    if n < 14:
        return (ts, orig, incl, 0, 0, 0, 0, 0, 0, b"", b"", 0, 0)
    dst = int.from_bytes(d[0:6], "big")
    src = int.from_bytes(d[6:12], "big")
    et = (d[12] << 8) | d[13]
    off = 14
    if et == ETH_VLAN and n >= 18:
        et = (d[16] << 8) | d[17]
        off = 18
    ipv = iplen = proto = sport = dport = 0
    sip = dip = b""
    l4 = None
    if et == ETH_IPV4 and n >= off + 20:
        ipv = 4
        ihl = (d[off] & 0x0F) * 4
        iplen = (d[off + 2] << 8) | d[off + 3]
        frag_offset = ((d[off + 6] << 8) | d[off + 7]) & 0x1FFF
        proto = d[off + 9]
        sip, dip = d[off + 12:off + 16], d[off + 16:off + 20]
        l4 = None if frag_offset else off + ihl
    elif et == ETH_IPV6 and n >= off + 40:
        ipv = 6
        iplen = ((d[off + 4] << 8) | d[off + 5]) + 40
        proto = d[off + 6]
        sip, dip = d[off + 8:off + 24], d[off + 24:off + 40]
        l4 = off + 40
    if proto in (6, 17) and l4 is not None and n >= l4 + 4:
        sport = (d[l4] << 8) | d[l4 + 1]
        dport = (d[l4 + 2] << 8) | d[l4 + 3]
    return (ts, orig, incl, src, dst, et, ipv, iplen, proto, sip, dip, sport, dport)


@dataclass(frozen=True)
class PcapSummary:
    """Whole-file facts, computed over *all* records (not only the kept ones)."""
    n_records: int
    n_kept: int
    first_ts: float | None
    last_ts: float | None
    n_out_of_order: int   # records whose timestamp is earlier than the previous record's


def load_packets(
    path: str | Path, macs: Iterable[str] | None = None
) -> tuple[np.ndarray, PcapSummary]:
    """Parse a pcap into a ``PACKET_DTYPE`` array plus a whole-file summary.

    If ``macs`` is given, only frames whose source or destination MAC is in it are kept
    (filtering happens on raw bytes before parsing, which keeps memory small).
    Records are returned in file order; callers must not assume time order.
    """
    keep = None
    if macs is not None:
        keep = {mac_to_int(m).to_bytes(6, "big") for m in macs}
    rows = []
    n = ooo = 0
    first = last = prev = None
    for ts, incl, orig, data in iter_pcap(path):
        n += 1
        if first is None or ts < first:
            first = ts
        if last is None or ts > last:
            last = ts
        if prev is not None and ts < prev:
            ooo += 1
        prev = ts
        if keep is not None and data[0:6] not in keep and data[6:12] not in keep:
            continue
        rows.append(_parse_frame(ts, incl, orig, data))
    summary = PcapSummary(n, len(rows), first, last, ooo)
    return np.array(rows, dtype=PACKET_DTYPE), summary


# --------------------------------------------------------------------------- timestamps
def parse_event_timestamps(path: str | Path, timezone: str) -> np.ndarray:
    """Return event times as UTC epoch seconds (float64), in file order.

    Raises ValueError for malformed lines, local times that are ambiguous or
    non-existent in ``timezone`` (DST transitions), or non-increasing timestamps.
    """
    tz = ZoneInfo(timezone)
    out = []
    with open(path, "r", encoding="utf-8") as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            local = dt.datetime.strptime(line, TIMESTAMP_FORMAT)
            a, b = local.replace(tzinfo=tz, fold=0), local.replace(tzinfo=tz, fold=1)
            if a.utcoffset() != b.utcoffset():
                raise ValueError(
                    f"{path}:{lineno}: {line!r} is ambiguous or non-existent in {timezone}"
                )
            out.append(a.timestamp())
    arr = np.asarray(out, dtype="f8")
    if arr.size > 1 and np.any(np.diff(arr) <= 0):
        raise ValueError(f"{path}: event timestamps are not strictly increasing")
    return arr


# --------------------------------------------------------------------------- discovery
@dataclass(frozen=True)
class CaptureInfo:
    scenario: str            # e.g. local-phone, remote-phone, ifttt, same-vendor
    setting: str             # standalone | smarthome
    device: str              # top-level device directory name
    variant: str | None      # event sub-directory (e.g. tplink-bulb-onoff) or None
    interface: str           # directory holding the pcap (wlan1, eth1, eth0, vpn, ...)
    pcap_path: Path
    timestamps_path: Path | None
    root: Path

    @property
    def relative_pcap(self) -> str:
        return self.pcap_path.relative_to(self.root).as_posix()

    @property
    def capture_id(self) -> str:
        parts = [self.scenario, self.setting, self.device]
        if self.variant:
            parts.append(self.variant)
        parts.append(self.pcap_path.stem)
        return "/".join(parts)

    @property
    def event_type(self) -> str:
        """Event category taken verbatim from the directory name; 'unspecified' when the
        dataset gives none. This is *not* an event-state (ON/OFF) label."""
        if self.variant is None:
            return "unspecified"
        prefix = self.device + "-"
        return self.variant[len(prefix):] if self.variant.startswith(prefix) else self.variant


def _visible(p: Path) -> bool:
    return not p.name.startswith("._")


def _single_timestamps_file(unit: Path) -> Path | None:
    ts_dir = unit / "timestamps"
    if not ts_dir.is_dir():
        return None
    files = sorted(p for p in ts_dir.glob("*.timestamps") if _visible(p) and p.is_file())
    if len(files) > 1:
        raise ValueError(f"{ts_dir}: expected one *.timestamps file, found {len(files)}")
    return files[0] if files else None


def discover_captures(root: str | Path) -> list[CaptureInfo]:
    """Enumerate ``<root>/evaluation-datasets/<scenario>/<setting>/<device>[/<variant>]``."""
    root = Path(root)
    base = root / "evaluation-datasets"
    if not base.is_dir():
        raise FileNotFoundError(f"{base} not found")
    found: list[CaptureInfo] = []

    def subdirs(p: Path) -> list[Path]:
        return sorted(c for c in p.iterdir() if c.is_dir() and _visible(c))

    for scenario in subdirs(base):
        for setting in subdirs(scenario):
            for device in subdirs(setting):
                if (device / "timestamps").is_dir():
                    units = [(device, None)]
                else:
                    units = [(v, v.name) for v in subdirs(device) if (v / "timestamps").is_dir()]
                for unit, variant in units:
                    ts_file = _single_timestamps_file(unit)
                    for iface in subdirs(unit):
                        if iface.name in NON_CAPTURE_DIRS:
                            continue
                        for pcap in sorted(iface.glob("*.pcap")):
                            if _visible(pcap) and pcap.is_file():
                                found.append(CaptureInfo(
                                    scenario=scenario.name, setting=setting.name,
                                    device=device.name, variant=variant,
                                    interface=iface.name, pcap_path=pcap,
                                    timestamps_path=ts_file, root=root,
                                ))
    return found
