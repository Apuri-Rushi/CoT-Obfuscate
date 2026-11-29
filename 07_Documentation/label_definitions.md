# Label Definitions (Milestone 1 validation, 2026-11-18)

Status (updated 2026-11-18, see `00_Project_Management/research_decisions.md`):
A **approved** as the primary task (D11); B **deferred** (D12, session confound);
C proposed (D13); event state (ON/OFF) **not supported** (D20).
Only annotations that exist in the PingPong release are used. No label below is inferred
from traffic content.

## Annotations that exist

| Annotation | Where | Meaning (per official sources) |
|---|---|---|
| Device | top-level directory name (`<scenario>/<setting>/<device>/`) | which physical device the capture targeted |
| Event category | sub-directory `<device>-<category>` (only some devices) | which app action was automated (onoff, intensity, color, mode, quickrun, fan, hvac, …) |
| Trigger time | `timestamps/*.timestamps`, one line per trigger | time the automation script logged *before* issuing the tap (`date` precedes `adb shell input tap` in the official `automation/clicker.sh`) |
| Triggering setup | scenario directory | local-phone, remote-phone, IFTTT, same-vendor, public-dataset (official manual) |

## Annotations that do **not** exist

* **Event state** (ON vs OFF, lock vs unlock, brighter vs dimmer). The manual says triggers are
  "typically binary" and the clicker script toggles the same button, but the initial state is
  not recorded. Odd/even trigger index is therefore a *parity* (A/B), not a state. It is not
  used as a label.
* **Device address.** Supplied indirectly by the official scripts as an IP (see
  `milestone1_validation.md` §1).
* **Packet-level ground truth** (which packets belong to the event).
* **Absence of activity.** Nothing in the dataset certifies that a device is idle at any time.

---

## A. Device identification — primary task (approved, D11)

* **Label:** `device` (directory name), e.g. `tplink-plug`.
* **Sample:** one window of traffic to/from that device's MAC. Event windows and
  no-scripted-event windows both carry the device label; results must be reported
  separately for each window kind.
* **What it represents:** "which of the N known devices produced this traffic", a
  closed-world classification over the devices in the training set.
* **Supported by:** directory structure (device) + MAC identified through the official
  `DEVICE_IP` (verification §1).
* **Usable now (MAC verified by official evidence, 14 captures, 11 devices):** amazon-plug,
  blossom-sprinkler, dlink-plug, dlink-siren, rachio-sprinkler, ring-alarm, sengled-bulb,
  tplink-bulb, tplink-plug, wemo-insight-plug, wemo-plug.
* **Must be excluded until verified:** ecobee-thermostat (fan, hvac), nest-thermostat. They
  remain in the processed data with `mac_verification = "unverified"` so the exclusion is
  explicit, not silent.
* **Known confounds:** each device's local-phone data comes from one or two capture
  sessions, so device and session are not separable within this subset (§4 of the
  validation report). sengled-bulb is the only device captured on the wired `eth1`
  interface, so interface-specific artefacts could identify it.

## B. Event-category classification — secondary task (deferred, D12)

* **Label:** `event_type` from the `<device>-<category>` directory, evaluated **within a
  device** (e.g. rachio `mode` vs `quickrun`). `unspecified` is *not* a category: it means
  the dataset names no category for that device, so such devices do not participate.
* **Sample:** event windows only.
* **What it represents:** which automated app action was triggered on a known device.
* **Candidate devices (≥ 2 categories in the processed set):** blossom-sprinkler
  (mode, quickrun), rachio-sprinkler (mode, quickrun), sengled-bulb (intensity, onoff), and
  ecobee-thermostat (fan, hvac; MAC unverified → excluded).
* **Critical limitation:** every category was recorded in a **separate capture session**
  (e.g. blossom quickrun 2019-01-14 vs mode 2019-04-15; sengled intensity 2019-04-17 vs onoff
  2019-04-24). Within the local-phone data the category label is perfectly confounded
  with session, so a within-capture split cannot show that a classifier learned the event
  rather than the session. A cross-session check is possible only for rachio (both
  categories also in remote-phone) and, if they are added later, the IFTTT tplink-bulb and
  hue-bulb categories.
* **Status:** not ready for reported results until a cross-session evaluation is available.

## C. Event vs. no-scripted-event detection — optional task (proposed)

* **Label:** `kind` ∈ {`event`, `background`}; background windows carry
  `event_type = no_scripted_event`.
* **Event window:** `[t − pre, t + post)` around a logged trigger time `t`.
* **No-scripted-event window:** same length, centred midway between consecutive triggers;
  guaranteed not to overlap any event window (checked in code).
* **What it represents:** whether the window contains a *scripted* trigger. It does **not**
  mean the device was inactive: in train+val, 62 % (15 s windows) to 75 % (30 s windows) of
  no-scripted-event windows contain device traffic (keep-alives, telemetry, unrelated
  activity). Conversely, an event window may contain no device packets if the device
  responds after the window (blossom-sprinkler-mode, odd triggers, ~17.7 s).
* **Supported by:** the timestamps files. Both classes come from the same session, so this
  task is not affected by the session confound that affects A and B.
* **Same exclusions as A.**

## Exclusions (none silent)

| Capture(s) | Task(s) | Reason | Where recorded |
|---|---|---|---|
| ecobee-thermostat fan, hvac; nest-thermostat | A, B, C (reported results) | MAC unverified; official script gives phone-side IP only | processed data (`mac_verification`), config |
| hue-bulb (local) | all | timestamps (2018-08-07) do not match pcaps (2019-09-11) | config comments, dataset report |
| tplink-bulb color, intensity (local) | all | official script: "No signature found"; device MAC not among local event-correlated hosts | config comments |
| arlo-camera, kwikset-doorlock, st-plug, roomba (local) | all | official script provides only phone-side IPs | config comments |
| all `unspecified` devices | B | no category annotation | this document |
