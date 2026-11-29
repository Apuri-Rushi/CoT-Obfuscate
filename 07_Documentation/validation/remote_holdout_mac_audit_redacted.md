# Remote-Holdout MAC Mapping Audit — public redacted version (2026-11-18)

Redacted copy of the audit of the six remote-phone device mappings used in
`05_Experiments/configs/traffic_config_remote_holdout.yaml`. The unredacted report (with
device MAC/IP values and identifiers of non-IoT hosts) is kept privately at
`07_Documentation/validation/private/remote_holdout_mac_audit.md`, which is git-ignored under
the PingPong data-sharing agreement. Redactions: all MAC addresses, all IP addresses,
identifiers of phones, laptops and the gateway, a DHCP hostname and a DHCP vendor class.
Results, method, provenance and counts are unchanged.

These six mappings are separate from the 14 accepted local-phone mappings (D14a) and are
used only in the remote-holdout configuration.

**Independence.** The audit did not reuse `verify_device_macs.py`, its binding cache or any
earlier result. A stand-alone stdlib scanner read each remote pcap in full. Local-phone
mappings were not used as evidence. Test labels, model outputs and metrics were not opened.

## Evidence sources

* **Official device-side IP:** `Code/Projects/PacketLevelSignatureExtractor/execute_signature_generation.sh`
  from `https://github.com/uci-plrg/pingpong`, commit `f3430ec011f8402654866dcf32552c6713ec953d`,
  SHA-256 `ff3f56cb7c8ba6738ae39eb3afc778c7b46963c5330da33bb55ad5b38ff32fe5`.
  Device-side designation per block:
  * all six blocks write their output to `*-onSignature-device-side.sig` /
    `*-offSignature-device-side.sig`;
  * amazon-plug, rachio-sprinkler (mode, quickrun) and ring-alarm are annotated
    `# Device Signature`, and dlink-plug `# DEVICE SIDE`;
  * the tplink-plug remote block is annotated only `# LAN signature`; its section
    (lines 760–831) states at line 793: "Phone side does not make sense as it is merely a
    subset of the device side".
  * The timestamps file named in every block matches the dataset's timestamps file for that
    pcap, confirming the block refers to this exact capture.
* **PCAPs:** the six files under `evaluation-datasets/remote-phone/standalone/` listed below.

## Method

For each pcap and official IP `A`, over all IPv4 frames: the Ethernet source MAC of frames
with source IP `A`; the Ethernet destination MAC of frames with destination IP `A`; the other
hop in both directions; ARP announcements for `A`; DHCP exchanges; IPs used by the configured
MAC; and the gateway MAC (most frames with public source IPs). `PASS` requires a single MAC
in both device directions equal to the configured MAC, not the gateway, and no conflicting MAC
for `A`. Phone, laptop and gateway MACs present in the captures were identified (by DHCP
hostname/vendor class or routing role) and none is a configured MAC.

## Results

| Device | Capture | Official device IP | Configured MAC | Observed MAC | Matching packets | Result |
|---|---|---|---|---|---:|---|
| amazon-plug | `amazon-plug.wlan1.remote.pcap` | [redacted] (line 42) | [redacted] | = configured | 10,282 (5,113 src + 5,169 dst) | **PASS** |
| dlink-plug | `dlink-plug.wlan1.remote.pcap` | [redacted] (line 194) | [redacted] | = configured | 14,847 (7,416 src + 7,431 dst) | **PASS** |
| rachio-sprinkler (mode) | `rachio-sprinkler-mode.wlan1.remote.pcap` | [redacted] (line 487) | [redacted] | = configured | 946 (425 src + 521 dst) | **PASS** |
| rachio-sprinkler (quickrun) | `rachio-sprinkler-quickrun.wlan1.remote.pcap` | [redacted] (line 431) | [redacted] | = configured | 1,482 (715 src + 767 dst) | **PASS** |
| ring-alarm | `ring-alarm.wlan1.remote.pcap` | [redacted] (line 525) | [redacted] | = configured | 19,311 (9,378 src + 9,933 dst) | **PASS** |
| tplink-plug | `tplink-plug.wlan1.remote.pcap` | [redacted] (line 801) | [redacted] | = configured | 11,578 (5,845 src + 5,733 dst) | **PASS** |

"src" = frames with IP source `A` whose Ethernet source is the observed MAC; "dst" = frames
with IP destination `A` whose Ethernet destination is the observed MAC. **Conflicting MAC
observations for the official IP: 0 in all six captures.** In every capture the other hop is
the gateway, and the configured MAC uses no IPv4 source address other than `A`.

## Per-mapping evidence

| Device | Frames in capture | ARP announcements for `A` by the configured MAC | In-capture DHCP grant of `A` to the configured MAC | Notes |
|---|---:|---|---|---|
| amazon-plug | 121,288 (3.77 h) | 292 replies | no | binding rests on traffic + ARP |
| dlink-plug | 79,055 (3.69 h) | 383 replies, 262 requests | no | 32 outbound frames to an mDNS multicast group (a group address, not a host); explicit `# DEVICE SIDE` |
| rachio-sprinkler (mode) | 106,767 (3.75 h) | 215 replies | **yes** | low device traffic but unambiguous |
| rachio-sprinkler (quickrun) | 107,009 (3.75 h) | 205 replies | no | the DHCP grant seen in the mode capture was **not** used for this conclusion |
| ring-alarm | 110,059 (4.49 h) | 342 replies | **yes** | — |
| tplink-plug | 69,395 (3.89 h) | 401 replies | no | device-side designation less explicit (see sources) |

## Final checks (at the time of the audit)

* Exactly six mappings audited.
* No modifications: SHA-256 of all 78 project files under `05_Experiments/`,
  `02_Datasets/processed/`, `04_Implementation/`, `00_Project_Management/` and `tests/`, plus
  size/mtime of all 1,089 raw files, identical before and after.
* The 14 local-phone mappings were unchanged; no dataset regenerated, no experiment rerun, no
  verification status changed.

## Summary

6 of 6 **PASS**, 0 FAIL, 0 INCONCLUSIVE. Two mappings carry an in-capture DHCP binding
(rachio-sprinkler mode, ring-alarm). The weakest link is the **tplink-plug** device-side
designation, which relies on output names and a section-level comment, not a block-level
"DEVICE SIDE" annotation. The pcap binding itself is unambiguous. The two rachio captures
have low traffic volume but no ambiguity.
