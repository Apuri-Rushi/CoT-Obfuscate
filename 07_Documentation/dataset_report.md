# Dataset Report

Status: **PingPong inspected and validated (2026-11-18). UNSW-IoTraffic and Deakin not
available locally.** Validation details: `milestone1_validation.md`.
Every statement below was checked against the files in `02_Datasets/raw/` unless it is
explicitly marked *inferred* or *unknown*.

## 1. Availability

| Candidate | Local status |
|---|---|
| PingPong (`02_Datasets/raw/PingPong/`) | Present, 41 GB, 1,089 files (185 pcaps, 43.3 GB by pcap size) |
| UNSW-IoTraffic | **Not present.** `PingPong/negative-datasets/UNSW/` contains only a README pointing to `https://iotanalytics.unsw.edu.au/iottraces` |
| UNB, YourThings (PingPong "negative" sets) | **Not present.** README stubs only |
| Deakin IoT Traffic Dataset | Not present |

The top-level PingPong `README` contains one sentence ("This is the PingPong dataset that
accompanies the PingPong 1.0 software release.") and no licence text; the software
repository (`github.com/uci-plrg/pingpong`, commit `f3430ec`) declares no licence either.

### Data-sharing agreement (PingPong Acceptable Use Agreement)

The terms are on the official request page
`https://athinagroup.eng.uci.edu/projects/pingpong/data` (checked 2026-11-18). Access is by
request form; a download link is emailed. Key terms (quoted from that page):

* Licence: "a limited, non-exclusive, non-transferable, non-assignable, and terminable
  license" to copy, modify and use the data "only for non-profit research and education".
  "No license is granted for any other purpose."
* Sharing: "You will not disclose the dataset to any other person other than those employed
  by your institute"; other entities must request access themselves.
* "You will make no attempts to reverse engineer, decrypt, or otherwise identify any
  personal information."
* Publications using the data "must cite the corresponding paper": R. Trimananda,
  J. Varmarken, A. Markopoulou, B. Demsky, "Packet-Level Signatures for Smart Home Devices",
  NDSS 2020, doi:10.14722/ndss.2020.24097. The team also asks to be sent a link to the
  publication.
* Data provided "AS IS"; access may be revoked for violations.

Project consequences: raw pcaps (`02_Datasets/raw/`), processed windows and device traces
(`02_Datasets/processed/`), trained models and results are git-ignored and must not be
pushed to a public repository or shared outside the institute. The tracked validation
JSON files in `07_Documentation/validation/` contain device MAC/IP addresses derived from
the data. Review them before making this repository public. The source archive `BTP-IOT/PingPong.tar.gz` lists exactly the extracted files
(plus one macOS `._PingPong` metadata entry); it contains no additional documentation.

## 2. Layout

```
evaluation-datasets/<scenario>/<setting>/<device>[/<device>-<event>]/
    timestamps/<name>.timestamps        one file per unit
    <iface>/<name>.pcap                 wlan1 | eth1 | eth0 | vpn | event | wlan
    signatures/, analyses/              empty (PingPong tool output folders)
```

| scenario / setting | pcaps | GB |
|---|---:|---:|
| local-phone / standalone | 27 | 3.56 |
| local-phone / smarthome | 95 | 23.33 |
| remote-phone / standalone | 6 | 0.23 |
| remote-phone / smarthome | 12 | 5.76 |
| ifttt / standalone | 12 | 0.65 |
| ifttt / smarthome | 22 | 8.63 |
| same-vendor / standalone | 5 | 0.66 |
| public-dataset / standalone | 4 | 0.44 |
| public-dataset / smarthome | 2 | 0.02 |

799 macOS AppleDouble files (`._*`) are present; they are metadata, not data, and are
ignored by the loader. `public-dataset/smarthome/` also contains two helper scripts
(`format-timestamps.py`, `underline_to_colon.py`) and a README describing how that
subset was assembled from a third-party dataset; they were read but not executed.

## 3. Formats

**pcap**: classic libpcap, magic `d4 c3 b2 a1` (little-endian, microsecond timestamps),
version 2.4, snaplen 262144, link type 1 (Ethernet). Checked on every file the pipeline
reads (the loader rejects anything else).

Per-packet metadata available: capture timestamp (µs), on-wire frame length, captured
length, full Ethernet/IP/TCP/UDP headers and payload (payload is mostly TLS-encrypted;
not used). Protocol mix in `local-phone/standalone/tplink-plug` (all hosts): TCP 214,698,
IPv6 36,607, UDP 35,568, ARP 5,955, EAPOL 272, ICMP 3.

Observed properties that matter for preprocessing:

* **Captures contain many LAN hosts**, not only the target device (they are taken on the
  router's `wlan1`/`eth*` interfaces). The device's address is not given anywhere in the
  dataset.
* **Out-of-order records** are common: 75 to 5,376 records per pcap among the 15 processed
  `wlan1` captures have a timestamp earlier than the preceding record (sengled `eth1`: 0).
* **Frames larger than a 1,514-byte Ethernet MTU occur** (max 20,397 bytes in the tplink-plug
  capture), consistent with segmentation offload on the capturing host (*inferred*).
  Packet sizes are therefore "as captured", not necessarily as transmitted on the air.
* Device IP addresses change between capture sessions (DHCP): the same LAN address belongs
  to different MACs on different days, while MAC addresses are stable across scenarios.

**timestamps**: plain text, one event per line, `MM/DD/YYYY HH:MM:SS AM|PM`, 1-second
resolution, **no timezone, no event-state label**. Every standalone file has exactly 100
lines (the public-dataset smarthome file has 80); consecutive events are 131–138 s apart
(all 51 standalone files).

*Inferred* timezone: **America/Los_Angeles** (DST-aware). Under this assumption all 100
events of every standalone capture (except hue-bulb, below) lie inside the pcap's time
range, with the capture starting 6–321 s before the first event. No other evidence for the
timezone exists in the dataset; the public-dataset README mentions "PST" offsets.

## 4. Labels: what exists and what does not

| Label | Available? | Source |
|---|---|---|
| Event occurrence time | Yes, 1 s resolution | `*.timestamps` |
| Device identity | Yes, per capture | directory name |
| Event category (onoff, intensity, color, mode, quickrun, fan, hvac, photo, watch) | Yes, for devices with sub-directories; otherwise **unspecified** | directory name |
| Event state (e.g. ON vs OFF) | **No** | official manual: triggers "typically binary"; initial state unrecorded |
| Device MAC / IP | Not in the dataset; device **IP** in the official software scripts | see §5 |
| Packet-level ground truth (which packets belong to the event) | **No** | — |

ON/OFF alternation is *not* assumed; no state labels are generated. The official clicker
script logs the timestamp *before* issuing the tap. Task-level label definitions:
`label_definitions.md`.

## 5. Device addresses

Candidate MACs were first inferred per capture: for each LAN host, packet rate inside
`[event − 1 s, event + 15 s]` divided by its rate outside ("lift"), plus the number of
events with ≥ 1 packet ("hits"), cross-checked against the same MAC in other scenarios.

**Verification (2026-11-18):** the official PingPong script
`execute_signature_generation.sh` gives a `DEVICE_IP` per pcap (device or phone side). In
the dataset pcaps each official IP maps to exactly one MAC. Result for the 17 configured
captures: 14 verified (10 same capture, 4 via the same device's IFTTT capture), 3
unverified (ecobee fan/hvac, nest: only phone-side IPs are given), 0 contradicted. Details:
`milestone1_validation.md` §1 and the public summary `validation/mac_verification_summary.json`.
The full MAC/IP evidence is in the git-ignored `validation/private/mac_verification.json`.
The 14 mappings were accepted on 2026-11-18 (D14a, `mac_verified: true`).

The host active in nearly every event window is the controlling phone according to the
official script's *PHONE SIDE* annotations. A second phone appears in the April 2019 ecobee
captures. Their addresses are recorded only in the private evidence.

**Storage of device addresses (2026-11-18):** device MACs and the official-evidence text
(with IPs) are kept in the git-ignored `05_Experiments/configs/private/device_mappings.yaml`.
The public pipeline configs reference it via `private_mappings` and contain only capture
lists, verification status and redacted evidence. The pipeline stops with an error if the
private file is missing. Rebuilding from the separated configs reproduced both frozen
processed datasets byte-for-byte.

## 6. Captures used in Milestone 1 (local-phone / standalone)

17 captures, 13 physical devices, 17 device|event classes:
amazon-plug; blossom-sprinkler (mode, quickrun); dlink-plug; dlink-siren;
ecobee-thermostat (fan, hvac); nest-thermostat; rachio-sprinkler (mode, quickrun);
ring-alarm; sengled-bulb (intensity, onoff — wired `eth1` capture); tplink-bulb (onoff);
tplink-plug; wemo-insight-plug; wemo-plug.

Excluded, with reason:

| Capture | Reason |
|---|---|
| hue-bulb (eth1, wlan1) | Timestamp file dated 2018-08-07; both pcaps captured 2019-09-11. 0/100 events inside capture. |
| arlo-camera | Best candidate lift 1.4 (continuous streaming masks events) |
| kwikset-doorlock, st-plug | No host with event-correlated traffic |
| roomba-vacuum-robot | Ambiguous (best lift 2.3) |
| tplink-bulb color, intensity | The onoff bulb's MAC is not among the top candidates |
| sengled-bulb wlan1 | Device not identifiable on wlan1; eth1 used |

Not yet used: smarthome captures (very large, many concurrent devices), remote-phone,
ifttt, same-vendor and public-dataset captures.

## 7a. Frozen Milestone 1 configuration (approved 2026-11-18; build 16:14 UTC)

Window `[t − 1 s, t + 30 s)`, sequence length 256, no packet-size cap, temporal-blocked split
60/20/20 with 1-event guard. 14 accepted MAC mappings (`mac_verified: true`; 10 same-capture,
4 other-capture), 3 unverified (ecobee fan/hvac, nest), which are kept in the output and
flagged per window (`mac_verification = unverified`; 597 windows).

`02_Datasets/processed/pingpong_m1` (within-session; 17 captures, 3,383 windows):

| split | event | no-scripted-event | event windows (verified devices) | empty event | empty no-scripted-event |
|---|---:|---:|---:|---:|---:|
| train | 1,003 | 1,003 | 826 | 0 | 250 |
| val | 323 | 323 | 266 | 0 | 85 |
| test | 340 | 323 | 280 | 2 | 81 |
| excluded (guard) | 34 | 34 | 28 | 0 | 7 |

* Packets per event window: median 49.5, p95 132, max 235; **0 windows truncated** at 256.
* No-scripted-event windows containing device traffic: 74.9 %.
* Post-build checks (`validation/processed_check_within_session.json`): mappings, unverified
  flagging, sequence length, split separation, train-only scalers and raw-file SHA-256 (34
  files vs previous build) all PASS. **Response check FAILS for 1 of 1,700 events.** All 48
  responses lost by the old 15 s window are now inside the window, but blossom-sprinkler-mode
  event 87 (test split) first responds at 31.6 s (median for that capture 2.8 s). Its
  window is empty. The approved 30 s window was not changed, because the finding comes from
  the test split.

`02_Datasets/processed/pingpong_m1_remote_holdout` (evaluation mode B; 14 accepted local
captures → train, 6 remote-phone captures → test; 3,980 windows): train 1,400 event + 1,386
no-scripted-event windows, test 600 + 594; 0 truncated; same check results (the same single
late response, here in the training part).

## 7. Observed window statistics (first build, 15 s / 100 packets; superseded by §7a)

* 3,383 windows = 17 × (100 event + 99 background).
* Median packets per window: event 38, background 3.
* Empty event windows: 49 of 1,700 — 48 from blossom-sprinkler-mode, 1 from
  blossom-sprinkler-quickrun. The blossom-mode MAC is officially verified; the device answers
  odd-indexed triggers after ~17.7 s, beyond the 15 s window (`milestone1_validation.md` §1).
* Oversize frames (> 1,514 B): 29 of 146,486 device frames (0.02 %), all outbound TCP and
  consistent with capture-side receive offload. No cap applied (§5 of the validation report).
* Sequence truncation at 100 packets: 100/199 windows (wemo-insight-plug), 92/199
  (wemo-plug), 24/199 (nest), 1/199 (amazon-plug).

## 8. Implications and open issues

1. Each device has **one** capture session in this subset, so device identity is confounded
   with session conditions (date, network state). Device-identification accuracy measured
   with a within-capture split may overstate generalisation. Cross-scenario evaluation
   (train local-phone, test remote-phone/ifttt) is supported by the `by_scenario` split;
   MACs for 6 remote-phone and 11 IFTTT standalone captures are verified by official IPs
   (`milestone1_validation.md` §4), but these captures are not yet in the config.
2. Without event-state labels, the attack task can be device identification, event-type
   classification, or event detection (event vs. no-scripted-event), not ON/OFF inference.
3. "Background" windows mean *no scripted event*, not *no device activity*.
4. UNSW-IoTraffic: assessed from official documentation only (`milestone1_validation.md`
   §6). Not downloaded; it supports device identification but has no event ground truth.
