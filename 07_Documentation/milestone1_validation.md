# Milestone 1 Validation Report (2026-11-18)

Scope: verification and descriptive analysis only. No model was trained and no new
experiment was run. Every number below comes from a script in
`04_Implementation/validation/` whose JSON output is in `07_Documentation/validation/`.
Raw data verified unchanged (size + mtime of all 1,089 files before/after).

---

## 1. Device MAC verification

**Sources searched.**
* Local: extracted `02_Datasets/raw/PingPong/` and the original `PingPong.tar.gz` (archive listing
  identical to the extracted tree except one macOS `._PingPong` metadata entry). No mapping
  file exists. The two shipped `*_signature-generation.log` files name device IPs.
* Official: `https://github.com/uci-plrg/pingpong` (commit `f3430ec`, 2025-01-08, no licence
  declared in the GitHub metadata), file
  `Code/Projects/PacketLevelSignatureExtractor/execute_signature_generation.sh`
  (SHA-256 `ff3f56cb…ff32fe5`), and the official manual `PingPong_1.0_Documentation.pdf`.
  The script assigns `DEVICE_IP` per pcap, annotated *DEVICE SIDE* / *PHONE SIDE* /
  *Phone Signature*. **It contains no MAC addresses.** The files were read as text and never executed.

**Method.** Official device-side IP for a pcap → MAC observed for that IP *inside that pcap*
(in all 55 official rows matched to a dataset pcap, 100 % of frames carrying the IP used a single MAC;
57 rows in total, 2 name pcaps absent from the release. *Corrected 2026-11-18: previously stated as 56*). Phone-side IPs
were never used as device evidence. The script's own annotations identify two phone IPs;
the host active in nearly every event window is one of them, which confirms the earlier
hypothesis that it is the controlling phone.

*Redaction note (2026-11-18):* MAC and IP values were removed from this public report under the
PingPong data-sharing agreement (`validation/publication_privacy_audit.md`). The full
mapping is in the git-ignored `validation/private/mac_verification.json`. Per-capture status,
script lines and binding counts are public in `validation/mac_verification_summary.json`.
"= inferred" means the MAC bound to the official IP equals the inferred MAC.

| Device / capture (local-phone) | Official MAC (via official IP) | Status | Evidence (official script) |
|---|---|---|---|
| amazon-plug | = inferred | verified (same capture) | device IP, line 24 |
| blossom-sprinkler mode | = inferred | verified (same capture) | DEVICE SIDE IP, line 145 |
| blossom-sprinkler quickrun | = inferred | verified (same capture) | DEVICE SIDE IP, line 99 |
| dlink-plug | = inferred | verified (same capture) | device IP, line 164 (+ remote, ifttt) |
| dlink-siren | = inferred | verified (other capture) | DEVICE SIDE IP in ifttt capture, line 251 |
| ecobee-thermostat fan | — | **unverified** | only a "Phone Signature" (phone) IP |
| ecobee-thermostat hvac | — | **unverified** | only a "Phone Signature" (phone) IP |
| nest-thermostat | — | **unverified** | only a PHONE SIDE IP |
| rachio-sprinkler mode | = inferred | verified (same capture) | device IP, line 469 |
| rachio-sprinkler quickrun | = inferred | verified (same capture) | device IP, line 413 |
| ring-alarm | = inferred | verified (same capture) | device IP, line 507 |
| sengled-bulb intensity (eth1) | = inferred | verified (same capture) | device IP, line 614; shipped log |
| sengled-bulb onoff (eth1) | = inferred | verified (same capture) | device IP, line 579; shipped log |
| tplink-bulb onoff | = inferred | verified (other capture) | device IP in ifttt capture, line 671 |
| tplink-plug | = inferred | verified (same capture) | device IP, line 768 |
| wemo-insight-plug | = inferred | verified (other capture) | device IP in ifttt capture, line 855 |
| wemo-plug | = inferred | verified (other capture) | device IP in ifttt capture, line 892 |

**Result: 10 verified in the same capture, 4 verified via another capture of the same
device, 3 unverified, 0 contradicted.** "Other capture" relies on the MAC being stable
across sessions, which holds in every device where it could be checked. No mapping was
auto-approved: `mac_verified` remains `false` in the config pending your acceptance;
the status is recorded in `mac_verification`.

Anomaly noted (not used): line 1045 sets a `DEVICE_IP` in a different subnet format for the
public-dataset wemo-insight-plug, with a comment saying that format is needed to generate a
particular packet length. In the pcap that IP belongs to the phone's MAC. It is a tool
workaround, not a device address.

### blossom-sprinkler-mode (48/100 empty event windows)

The MAC is **correct** (official DEVICE SIDE IP). The empty windows are a window-length
artefact:

| | even-indexed triggers | odd-indexed triggers |
|---|---|---|
| first device packet after trigger (median) | 1.5 s | **17.7 s** |
| empty `[t−1, t+15)` windows | 1 | 47 |
| phone's first packet (median) | 1.4 s | 1.3 s |

The device reacts later to every other trigger. This is consistent with the script's
note that no OFF signature exists for the device side. Which parity is ON is **not
recorded**, so no state label is derived. A 30 s window captures all 100 responses (§3).

---

## 2. Label quality

Full definitions: `label_definitions.md`. Key findings:
* **Device (A)** is reliable for the 14 verified captures. ecobee and nest are excluded from
  reported results until verified.
* **Event category (B)** exists for 4 devices only and is **perfectly confounded with
  capture session** in local-phone data. Not ready for reported results.
* **Event vs no-scripted-event (C)** is well-defined from timestamps. "No scripted event" ≠
  inactivity: 62–75 % of such windows contain device traffic.
* **Event state** does not exist. The official manual says triggers are "typically binary";
  the initial state is unrecorded.
* The trigger timestamp is logged **before** the tap (official `clicker.sh`), so
  `pre_event_s = 1 s` is sufficient. Responses can arrive up to ~18 s later.

---

## 3. Window and sequence-length sensitivity (train + val only)

Test split not inspected. Windows rebuilt in memory with the production pipeline; `pre = 1 s`.
Usable = event windows with ≥ 1 device packet; 78 event windows per class in train+val.

| post (s) | empty event | empty no-scripted-event | truncated @100 | @200 | @500 | usable/class (min–max) | balance min/max |
|---:|---:|---:|---:|---:|---:|---|---:|
| 5 | 5.0 % | 52.0 % | 4.0 % | 0 | 0 | 43–78 | 0.55 |
| 10 | 2.9 % | 43.6 % | 12.7 % | 0 | 0 | 43–78 | 0.55 |
| 15 (current) | 2.7 % | 38.2 % | 13.1 % | 0 | 0 | 43–78 | 0.55 |
| 30 | **0.0 %** | 25.3 % | 18.5 % | **0** | 0 | **78–78** | **1.00** |

Classes driving the differences:
* blossom-sprinkler|mode: 45 % empty at 5/10/15 s, 0 % at 30 s (delayed odd-trigger response).
* rachio-sprinkler|quickrun: 31 % empty at 5 s, ≤ 1 % at ≥ 10 s.
* Truncation at 100 packets: wemo-insight 100 %, wemo-plug 99–100 % (≥ 10 s), ring-alarm
  51 % and tplink-plug 36 % at 30 s, nest 21–27 %.
* Maximum packets in any train/val event window: 133 (5 s), 192 (10 s), 194 (15 s), 194 (30 s).

**Do conclusions change?** Yes, materially:
1. With ≤ 15 s windows one class loses 45 % of its samples, so class balance and any per-class
   metric depend on the window length. At 30 s every class is complete.
2. With a 100-packet limit, two device classes are truncated in essentially every window, so
   sequence models would never see their full event traffic. 200 packets truncates nothing
   at any tested window length; 500 adds only padding.

**Recommendation (pending approval, D15/D16):** `post_event_s = 30`, `sequence_length = 200`.
Both were chosen from train/val statistics only. The margin at 200 is small (max 194), so
256 is a reasonable alternative. The config is **unchanged** until approved.

---

## 4. Session confounding

**Why the current split does not show generalisation to unseen sessions.** The
`temporal_blocked` split takes train, val and test from the *same* ~4-hour capture of each
device (one session per device|category). Everything constant within a session is shared
across splits: the network state, the cloud endpoints and their IPs, TLS session behaviour,
firmware version, background traffic and the date. A classifier can exploit these instead of
device behaviour. For task B the category is entirely determined by the session. The split
prevents *temporal* leakage within a session; it does not test *cross-session*
generalisation.

**Cross-scenario support.** `split.strategy: by_scenario` exists (tested) but the config lists
only local-phone captures, so it cannot run yet. Candidate held-out sessions, with
official device IPs mapping to the same MAC as the local capture:

| Device | local-phone (Nov 2018 – Apr 2019) | remote-phone (Dec 2019) | IFTTT (Dec 2019) |
|---|---|---|---|
| amazon-plug | ✓ | ✓ verified | — |
| dlink-plug | ✓ | ✓ verified | ✓ verified |
| dlink-siren | ✓ | — | ✓ verified |
| rachio-sprinkler mode | ✓ | ✓ verified | — |
| rachio-sprinkler quickrun | ✓ | ✓ verified | ✓ verified |
| ring-alarm | ✓ | ✓ verified | — |
| tplink-bulb onoff | ✓ | — | ✓ verified |
| tplink-plug | ✓ | ✓ verified | ✓ verified |
| wemo-insight-plug | ✓ | — | ✓ verified |
| wemo-plug | ✓ | — | ✓ verified |

All remote-phone and IFTTT standalone captures listed have 100/100 events inside their capture
window (earlier sweep). The sessions are 7–13 months after the local ones and use a different
triggering path (remote phone via the cloud, or IFTTT). That shift is confounded with the
session shift, which makes it a harder, more realistic test, but one that cannot separate
the two causes.

**Not claimed:** no cross-session generalisation has been measured. It requires (i) adding
these captures to a config, (ii) an approved attacker baseline, and (iii) running it.

---

## 5. Packet sizes and the simulator delay model

### Packet sizes (device frames before each capture's test period)

* 146,486 device frames; **29 (0.02 %) exceed 1,514 B**, in 4 captures (wemo-insight 14,
  wemo-plug 11, ring-alarm 3, nest 1). Byte share ≤ 0.9 % per capture.
* All 29 are TCP, all **outbound** (frames the router received from the device), all have an
  IP total-length field equal to `frame_len − 14`, and 24/29 carry a TCP payload that is an
  exact multiple of the flow's MSS. The remaining 5 fit a final partial segment.
  This pattern is consistent with receive-offload aggregation (GRO/LRO) on the capturing
  router, i.e. several on-air segments recorded as one frame. This is an *inference*: the
  release does not document the capture host's offload settings.
* The 20,397-byte frames reported earlier belong to **other hosts** in the capture, not to
  any configured device.
* **Decision proposed: no cap and no normalisation** for device traffic; the effect is
  negligible. If needed later, re-segmentation into MSS-sized packets would be the
  principled normalisation (not implemented).
* Separately, the simulator's `max_packet_size` (cap on *padding*) should be set to 1,514 B
  for realism when padding actions exist. This is a simulator constraint, not data
  normalisation.

### Delay model (`traffic_replay.py`)

* **Distribution:** none. The simulator draws no random numbers. Delay `δ_i ≥ 0` is
  supplied per packet by the caller. Any jitter distribution (and its seed) belongs to the
  future policy/baseline, which must use `np.random.Generator(seed)` from the config.
* **Emission rule:** `e_i = max(t_i + δ_i, L_{d_i})`, where `L_d` is the last emission time
  in direction `d` (real or dummy). Dummies are emitted at `max(t_i, L_d)` before packet
  *i*. Added latency `a_i = e_i − t_i ≥ δ_i`.
* **Overhead:** `total_delay_s = Σ a_i` and `max_delay_s = max a_i` over real packets
  (this includes FIFO-induced waiting, not only requested delay); `padding_bytes`,
  `dummy_bytes`, `dummy_packets`, `byte_overhead_ratio = added / original bytes`.
* **Verified by new tests:** ordering (per-direction FIFO, every real packet once, never
  early, never shrunk, cap respected), overhead accounting identities, and determinism
  across 5 seeded random action sequences (200 packets each).
* **Unrealistic patterns found (model NOT replaced; decision needed):**
  1. *Zero-gap bursts.* Packets queued behind a delayed packet are emitted at the same
     instant (no serialisation time). This is a detectable artefact; pinned by
     `test_known_limitation_fifo_collapses_queued_packets_to_zero_gap`.
  2. *Cross-direction causality is not enforced.* Delaying an outbound request does not
     delay the inbound response, which can then be emitted before its request.
  3. *Dummies only at real-packet instants.* The model cannot inject traffic during idle
     gaps, which limits shaping, and dummy timing reveals real-packet timing.
  4. *No latency bound.* FIFO waiting can accumulate without limit; utility constraints are
     not modelled.
  Options: add serialisation time `size/bandwidth`; a joint or flow-aware FIFO; time-driven
  steps for injection during gaps; a maximum-latency parameter. Each needs a documented
  decision and tests before adoption.

---

## 6. UNSW-IoTraffic as a complementary dataset

Official sources: Dryad record doi:10.5061/dryad.w0vt4b94b (published 2025-08-29) and
`iotanalytics.unsw.edu.au/unsw-iotraffic.html`. Descriptor paper: Wannigama, Sivanathan,
Habibi Gharakheili, IEEE Data Descriptions, 2025, doi:10.1109/IEEEDATA.2025.3602010.

| Question | Finding |
|---|---|
| Device labels | 27 devices. Name + MAC in the PCAP filename (`<Device>_<MAC>.pcap`) and in `device_pcap_summary.csv` (name, MAC, first/last seen, packets, flows) |
| Device-specific PCAPs | Yes, 27 per-device raw PCAPs with full headers and payloads. No MAC inference needed |
| Event ground truth | **No.** README: "No ground-truth annotations of events or interactions are provided." |
| Duration | ≈203 days (setup, idle, interactions), timestamps in UTC; 95.5 M packets |
| Licence | Not stated on the record page. Dryad publishes datasets under CC0 per its policies; to be confirmed on the record before use |
| Archives (Dryad sizes) | `pcaps.zip` 13.92 GB; `flows.zip` 95.51 MB; `protocols.zip` 186.96 MB; `scripts.zip` 34.38 MB; `device_pcap_summary.csv` 1.84 KB; `README.md` 11.19 KB; `UNSW-IoTraffic.zip` 14.24 GB (everything) |

**Suitability.** It supports **task A only** (device identification), not B or C. Its main
value is the **cross-session** test that PingPong lacks: 203 days per device allows
training on early weeks and testing on later weeks of the same device. As a cross-*dataset*
test (train PingPong → test UNSW) it is weak unless device models overlap, which is unknown
until the device list is read. Its capture point and offload behaviour may differ from
PingPong's.

**Minimum useful download (recommendation, not performed):** first `device_pcap_summary.csv`
(1.84 KB) and `README.md` (11.19 KB), to check the device list, licence notes and per-device
volumes. Then `pcaps.zip` (13.92 GB), which is needed for packet-level features and replay.
`flows.zip` is insufficient for packet sequences and timing perturbation.
