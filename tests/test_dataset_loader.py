import datetime as dt

import numpy as np
import pytest

from conftest import (DEV_MAC, GW_MAC, OTHER_MAC, PINGPONG_ROOT, eth_arp, eth_ipv4, eth_ipv6,
                      write_pcap)
from traffic.dataset_loader import (
    PcapFormatError, discover_captures, int_to_mac, ip_to_str, iter_pcap, load_packets,
    mac_to_int, parse_event_timestamps,
)


def _frames():
    return [
        (100.000001, eth_ipv4(DEV_MAC, GW_MAC, "192.168.1.10", "1.2.3.4", 6, 5000, 443, 30)),
        (100.5, eth_ipv4(GW_MAC, DEV_MAC, "1.2.3.4", "192.168.1.10", 17, 53, 6000, 5)),
        (101.0, eth_ipv6(DEV_MAC, GW_MAC)),
        (101.5, eth_arp(DEV_MAC)),
        (102.0, eth_ipv4(OTHER_MAC, GW_MAC, "192.168.1.20", "8.8.8.8")),
        (103.0, eth_ipv4(DEV_MAC, GW_MAC, "192.168.1.10", "1.2.3.4", vlan=True), 1600),
    ]


def test_mac_roundtrip():
    assert int_to_mac(mac_to_int("AA:bb:CC:00:00:01")) == "aa:bb:cc:00:00:01"
    with pytest.raises(ValueError):
        mac_to_int("aa:bb:cc")


def test_load_packets_fields(tmp_path):
    p = write_pcap(tmp_path / "a.pcap", _frames())
    pk, summ = load_packets(p)
    assert summ.n_records == 6 and summ.n_kept == 6 and summ.n_out_of_order == 0
    assert summ.first_ts == pytest.approx(100.000001) and summ.last_ts == pytest.approx(103.0)
    assert pk["ts"][0] == pytest.approx(100.000001, abs=1e-7)
    tcp, udp, v6, arp, other, vlan = pk
    assert (tcp["ip_version"], tcp["proto"], tcp["src_port"], tcp["dst_port"]) == (4, 6, 5000, 443)
    assert tcp["ip_len"] == 20 + 20 + 30
    assert tcp["frame_len"] == 14 + 20 + 20 + 30
    assert ip_to_str(tcp["src_ip"], 4) == "192.168.1.10"
    assert ip_to_str(udp["dst_ip"], 4) == "192.168.1.10"
    assert (udp["proto"], udp["src_port"]) == (17, 53)
    assert v6["ip_version"] == 6 and v6["src_port"] == 5353
    assert arp["ip_version"] == 0 and arp["ethertype"] == 0x0806 and arp["ip_len"] == 0
    assert int_to_mac(other["src_mac"]) == OTHER_MAC
    assert vlan["ethertype"] == 0x0800 and vlan["ip_version"] == 4
    assert vlan["frame_len"] == 1600 and vlan["cap_len"] < 1600  # orig_len preserved


def test_ip_with_trailing_zero_octet_roundtrips(tmp_path):
    p = write_pcap(tmp_path / "z.pcap", [(1.0, eth_ipv4(DEV_MAC, GW_MAC, "10.0.0.0", "1.2.0.0"))])
    pk, _ = load_packets(p)
    assert ip_to_str(pk["src_ip"][0], 4) == "10.0.0.0"
    assert ip_to_str(pk["dst_ip"][0], 4) == "1.2.0.0"


def test_mac_filter_keeps_both_directions_only(tmp_path):
    p = write_pcap(tmp_path / "a.pcap", _frames())
    pk, summ = load_packets(p, macs=[DEV_MAC])
    assert summ.n_records == 6 and summ.n_kept == 5
    assert OTHER_MAC not in {int_to_mac(m) for m in pk["src_mac"]}


@pytest.mark.parametrize("magic,nanos", [
    (b"\xa1\xb2\xc3\xd4", False), (b"\x4d\x3c\xb2\xa1", True), (b"\xa1\xb2\x3c\x4d", True)])
def test_other_byte_orders_and_resolutions(tmp_path, magic, nanos):
    p = write_pcap(tmp_path / "b.pcap", _frames()[:2], magic=magic, nanos=nanos)
    pk, _ = load_packets(p)
    assert pk["ts"][0] == pytest.approx(100.000001, abs=1e-7)
    assert pk["src_port"][0] == 5000


def test_out_of_order_records_are_counted(tmp_path):
    f = _frames()
    p = write_pcap(tmp_path / "o.pcap", [f[1], f[0], f[2]])
    _, summ = load_packets(p)
    assert summ.n_out_of_order == 1 and summ.first_ts == pytest.approx(100.000001)


def test_rejects_pcapng_non_ethernet_and_truncation(tmp_path):
    ng = tmp_path / "x.pcapng"
    ng.write_bytes(b"\x0a\x0d\x0d\x0a" + b"\0" * 40)
    with pytest.raises(PcapFormatError, match="pcapng"):
        list(iter_pcap(ng))
    raw = write_pcap(tmp_path / "raw.pcap", _frames()[:1], linktype=101)
    with pytest.raises(PcapFormatError, match="link type"):
        list(iter_pcap(raw))
    good = write_pcap(tmp_path / "t.pcap", _frames()[:2])
    trunc = tmp_path / "trunc.pcap"
    trunc.write_bytes(good.read_bytes()[:-5])
    with pytest.raises(PcapFormatError, match="truncated"):
        list(iter_pcap(trunc))


def test_timestamps_pst_pdt_conversion(tmp_path):
    f = tmp_path / "e.timestamps"
    f.write_text("11/08/2018 01:28:23 PM\n\n04/17/2019 09:00:00 AM\n")
    ev = parse_event_timestamps(f, "America/Los_Angeles")
    exp = [dt.datetime(2018, 11, 8, 21, 28, 23, tzinfo=dt.timezone.utc).timestamp(),   # PST
           dt.datetime(2019, 4, 17, 16, 0, 0, tzinfo=dt.timezone.utc).timestamp()]     # PDT
    np.testing.assert_allclose(ev, exp)


@pytest.mark.parametrize("line", ["11/04/2018 01:30:00 AM",   # ambiguous (fall back)
                                  "03/10/2019 02:30:00 AM"])  # non-existent (spring fwd)
def test_timestamps_reject_dst_ambiguity(tmp_path, line):
    f = tmp_path / "e.timestamps"
    f.write_text(line + "\n")
    with pytest.raises(ValueError, match="ambiguous or non-existent"):
        parse_event_timestamps(f, "America/Los_Angeles")


def test_timestamps_reject_non_monotonic_and_malformed(tmp_path):
    f = tmp_path / "e.timestamps"
    f.write_text("11/08/2018 01:28:23 PM\n11/08/2018 01:28:23 PM\n")
    with pytest.raises(ValueError, match="strictly increasing"):
        parse_event_timestamps(f, "America/Los_Angeles")
    f.write_text("2018-11-08 13:28:23\n")
    with pytest.raises(ValueError):
        parse_event_timestamps(f, "America/Los_Angeles")


def test_discovery_skips_appledouble_and_parses_variants(synthetic_dataset, tmp_path):
    root = synthetic_dataset["root"]
    # add a variant-style device next to the plain one
    unit = root / "evaluation-datasets" / "ifttt" / "standalone" / "toy-bulb" / "toy-bulb-onoff"
    (unit / "timestamps").mkdir(parents=True)
    (unit / "timestamps" / "x.timestamps").write_text("11/08/2018 01:00:00 PM\n")
    write_pcap(unit / "eth1" / "toy-bulb-onoff.eth1.ifttt.pcap", _frames()[:1])
    caps = {c.capture_id: c for c in discover_captures(root)}
    assert set(caps) == {
        "local-phone/standalone/toy-plug/toy-plug.wlan1.local",
        "ifttt/standalone/toy-bulb/toy-bulb-onoff/toy-bulb-onoff.eth1.ifttt",
    }
    plain = caps["local-phone/standalone/toy-plug/toy-plug.wlan1.local"]
    assert plain.event_type == "unspecified" and plain.interface == "wlan1"
    assert plain.timestamps_path.name == "toy-plug-nov-8-2018.timestamps"
    variant = caps["ifttt/standalone/toy-bulb/toy-bulb-onoff/toy-bulb-onoff.eth1.ifttt"]
    assert variant.event_type == "onoff" and variant.interface == "eth1"


# ---------------------------------------------------------------- real dataset (read-only)
TPLINK = (PINGPONG_ROOT / "evaluation-datasets/local-phone/standalone/tplink-plug")
PRIVATE_MAPPINGS = PINGPONG_ROOT.parents[2] / "05_Experiments/configs/private/device_mappings.yaml"
TPLINK_PCAP_KEY = "evaluation-datasets/local-phone/standalone/tplink-plug/wlan1/tplink-plug.wlan1.local.pcap"


@pytest.mark.real_data
@pytest.mark.skipif(not TPLINK.exists() or not PRIVATE_MAPPINGS.exists(),
                    reason="PingPong raw data or private device mapping not present")
def test_real_tplink_capture_events_inside_window():
    import yaml
    mac = yaml.safe_load(PRIVATE_MAPPINGS.read_text(encoding="utf-8"))["mappings"][TPLINK_PCAP_KEY]["device_mac"]
    pcap = TPLINK / "wlan1" / "tplink-plug.wlan1.local.pcap"
    ts = TPLINK / "timestamps" / "tplink-plug-nov-8-2018.timestamps"
    pk, summ = load_packets(pcap, macs=[mac])
    ev = parse_event_timestamps(ts, "America/Los_Angeles")
    assert len(ev) == 100
    assert summ.first_ts <= ev[0] and ev[-1] <= summ.last_ts
    assert summ.n_kept > 0 and summ.n_kept < summ.n_records
