# Validation Artifact Privacy and Publication Audit (2026-11-18)

> **Implementation status (added later on 2026-11-18, Step 3):** the recommendations below were
> implemented. The full `mac_verification.json`, the bindings cache and the unredacted remote
> audit were moved to the git-ignored `validation/private/`. Public
> `mac_verification_summary.json` and `remote_holdout_mac_audit_redacted.md` were created.
> Device MACs moved to the git-ignored `05_Experiments/configs/private/device_mappings.yaml`.
> Personal-device identifiers were removed from the public docs, and `.gitignore` was updated.
> The audit text below is kept as written; file locations it names are those at audit time.

Read-only audit. No file was modified or deleted, nothing was committed, and no dataset or
experiment was regenerated. Identifiers are counted, not listed. Example values appear only
where needed to name a category.

Governing constraint: the PingPong Acceptable Use Agreement (AUA) as documented in
`07_Documentation/dataset_report.md` §1. Its explicit terms are: use only for non-profit
research and education; "You will not disclose the dataset to any other person other than
those employed by your institute"; no attempts to "identify any personal information";
publications must cite the NDSS 2020 paper. The AUA does **not** state whether derived
metadata (e.g. addresses extracted from the pcaps) counts as "the dataset". Where that
matters, files are marked `REVIEW_AGREEMENT` rather than assumed allowed or forbidden.

---

## 1. Executive summary

* **Nothing sensitive is in Git history.** The only commit (`df862c8`) contains 5
  setup files. All validation artifacts are **untracked**, but none are git-ignored, so
  `git add .` would stage all of them. A GitHub remote (`origin`) is configured; its
  visibility was not checked (doing so would send the repository name to an external service).
* Raw data, processed data, device traces, model checkpoints, RF result JSONs and `.venv`
  are correctly git-ignored.
* Of the 6 validation JSON files, **4 are aggregate-only and safe to publish**
  (`packet_sizes.json`, `processed_check_within_session.json`,
  `processed_check_remote_holdout.json`, `window_sensitivity.json`), **1 is a regenerable
  cache that should stay private**
  (`mac_verification.bindings_cache.json`), and **1 needs an agreement decision**
  (`mac_verification.json`).
* The Markdown audit report `remote_holdout_mac_audit.md` contains **identifiers of
  non-IoT hosts**: two phone/laptop MACs, the gateway MAC, a laptop DHCP hostname and an
  Android DHCP vendor class. These identify people's devices rather than the studied IoT
  devices and should be redacted before any publication, independent of the AUA question.
* Outside the JSON scope, the **pipeline configs, `dataset_report.md` and
  `milestone1_validation.md` also contain device MACs/IPs**, and two of them contain
  phone MACs. The configs need the device MACs to run, so redaction there requires a
  structural change (§6).

## 2. Git tracking status

| Item | Status |
|---|---|
| Commits | 1 (`df862c8`): `.gitignore`, `CLAUDE.md`, 3 files in `00_Project_Management/` |
| `07_Documentation/validation/*.json` (6 files) | untracked, **not ignored** |
| `07_Documentation/validation/*.md` (audit reports) | untracked, not ignored |
| `02_Datasets/raw/*`, `02_Datasets/processed/*` (incl. `device_traces/`, `manifest.json`) | ignored ✓ |
| `05_Experiments/checkpoints/*` (`*.joblib`), `05_Experiments/results/*` | ignored ✓ (by directory; `*.joblib` has no global rule) |
| `.venv/` | ignored ✓ |
| `05_Experiments/configs/*.yaml` | untracked, not ignored; contain MACs/IPs (§4) |
| `01_Literature/Research_Papers/` (34 PDFs) | untracked, **not ignored**. Publisher PDFs; a copyright question, not a PingPong one |
| Remote | `origin` → GitHub (visibility unverified) |

No raw or processed dataset, checkpoint or result file is tracked or would be staged by
`git add .`.

## 3. Per-file privacy classification

| File | Size | Categories present | Classification |
|---|---:|---|---|
| `mac_verification.bindings_cache.json` | 8.5 KB | MACs (19 distinct, incl. phone MACs), LAN IPs (24), capture paths, device names | **KEEP_PRIVATE** |
| `mac_verification.json` | 49.5 KB | MACs (21 distinct, incl. 2 phone MACs), LAN IPs (24), capture paths, official-script line refs and notes, device names, SHA-256 of the official script | **REVIEW_AGREEMENT** |
| `packet_sizes.json` | 8.9 KB | device names, capture ids; per-capture aggregate counts | **SAFE_TO_PUBLISH** |
| `processed_check_within_session.json` | 2.0 KB | device names, 4 capture ids, aggregate check results, relative processed path | **SAFE_TO_PUBLISH** |
| `processed_check_remote_holdout.json` | 1.7 KB | device names, 1 capture id, aggregate check results, relative processed path | **SAFE_TO_PUBLISH** |
| `window_sensitivity.json` | 28.9 KB | device\|event class names; per-class aggregate statistics | **SAFE_TO_PUBLISH** |
| `remote_holdout_mac_audit.md` (additional, Markdown) | 9.9 KB | MACs (9 distinct: 5 device, 2 personal hosts, gateway, …), LAN IPs, laptop DHCP hostname, Android vendor class, packet counts | **PUBLISH_AFTER_REDACTION** |

Reasons:

* **bindings_cache — KEEP_PRIVATE.** A performance cache: per-(capture, IP) MAC frame counts
  copied directly out of the pcaps, including phone MACs. It adds no evidence beyond
  `mac_verification.json` and is regenerated automatically by `verify_device_macs.py`.
  Removing it has no reproducibility cost. It should be git-ignored.
* **mac_verification.json — REVIEW_AGREEMENT.** This is the main label-quality evidence
  (verified/unverified status per capture, official script line numbers, binding share).
  It also contains the full device MAC↔IP↔capture mapping extracted from the dataset, plus
  two smartphone MACs. Whether publishing per-device addresses derived from the pcaps counts as
  "disclosing the dataset" is not settled by the AUA text. The phone MACs belong to people's
  personal devices and should not be published either way: the AUA's personal-information
  clause makes this prudent, not explicitly mandated. Anonymising the MACs alone would not
  resolve the question, because capture paths, IPs and line references still tie each
  record to dataset content.
* **packet_sizes / processed_check_* / window_sensitivity — SAFE_TO_PUBLISH.** Aggregate
  statistics (counts, rates, maxima) keyed by device names and capture ids. Device names and
  capture paths are the dataset's public directory structure: they appear in the official
  PingPong repository scripts and manual. This is the normal level of detail for research
  reporting. No MAC, IP, timestamp or personal identifier is present.
* **remote_holdout_mac_audit.md — PUBLISH_AFTER_REDACTION.** The PASS/FAIL outcomes, method
  and packet counts are publishable research evidence. Before publication, remove the
  non-IoT host identifiers (laptop hostname, Android vendor class, phone/laptop MACs,
  gateway MAC). The IoT device MACs/IPs in its table fall under the same REVIEW_AGREEMENT
  question as `mac_verification.json`.

## 4. Sensitive information categories found

| Category | Where found (validation dir) | Notes |
|---|---|---|
| IoT device MAC addresses | bindings_cache, mac_verification.json, remote audit .md | Also in both pipeline configs, `dataset_report.md`, `milestone1_validation.md` |
| Personal-device MACs (smartphones, laptop) | bindings_cache, mac_verification.json (2 phone MACs), remote audit .md (2 more hosts) | Also in `dataset_report.md`, `milestone1_validation.md`, `traffic_config.yaml` (1 phone MAC inside an evidence string) |
| Gateway MAC | remote audit .md | Network infrastructure identifier |
| DHCP hostname / vendor class | remote audit .md only | Laptop hostname is the most personally identifying item found |
| Private/LAN IPv4 | bindings_cache, mac_verification.json, remote audit .md | Also in both configs and two docs; RFC 1918 addresses, low intrinsic sensitivity |
| Public IPv4 | **none** | Cloud endpoint IPs are not stored in any audited file |
| Capture identifiers / pcap filenames | all JSON files except window_sensitivity | Mirror the public dataset layout |
| Device identities (names) | all files | Dataset directory names; published by the dataset authors |
| Exact timestamps (epoch / ISO) | **none** in validation JSON | Event timestamps exist only in raw data and git-ignored processed files |
| Dataset paths | relative paths only (`02_Datasets/processed/...`, `evaluation-datasets/...`) | No absolute local paths or user names found. The apparent matches were `https://` URLs |
| Model / experiment metadata | none in validation dir | RF results (with model hashes, git state) live in ignored `05_Experiments/results/` |
| Official-script provenance (URL, commit, SHA-256) | mac_verification.json | Public information; needed for reproducibility |

## 5. Reproducibility impact of redaction

| Artifact | Needed for | Impact if withheld or redacted | Public alternative |
|---|---|---|---|
| bindings_cache | nothing (speed only) | none | none needed; regenerated on demand |
| mac_verification.json | auditing label quality (D14) and supporting the claim "14 mappings verified from official evidence" | without it, readers cannot see per-capture verification status | publish a redacted summary: capture id, status, verification method, official script line, binding share, without MAC/IP. Anyone with dataset access reproduces the full file by running `verify_device_macs.py` against the pinned official script (commit + SHA-256 already documented in `reproducibility.md`) |
| packet_sizes, processed_check_*, window_sensitivity | integrity checks, preprocessing decisions D15–D17, support for published claims | none (publishable as is) | — |
| remote audit .md | supporting the remote-holdout evaluation | removing host identifiers loses nothing scientific | redacted copy with device MACs replaced per the agreement decision |
| pipeline configs (`traffic_config*.yaml`) | **reproducing preprocessing**: the pipeline needs device MACs to filter traffic | removing MACs breaks the pipeline unless they come from elsewhere | keep MACs in a git-ignored local file, or derive them at run time from the official script + dataset; the public config keeps capture lists and evidence status only |

Essential aggregate evidence (counts, rates, verification outcomes, provenance hashes)
can be public. Raw identifiers (MAC↔IP↔capture bindings) are reproducible by anyone who
obtains the dataset under the AUA, so publishing them is not required for reproducibility.

## 6. Recommended public/private artifact structure

```
07_Documentation/validation/
  public/                               # committed
    packet_sizes.json
    processed_check_within_session.json
    processed_check_remote_holdout.json
    window_sensitivity.json
    mac_verification_summary.json       # NEW (redacted): status/method/line/share, no MAC/IP
    remote_holdout_mac_audit_redacted.md
    publication_privacy_audit.md
  private/                              # git-ignored
    mac_verification.json               # full evidence (until REVIEW_AGREEMENT resolved)
    mac_verification.bindings_cache.json
    remote_holdout_mac_audit.md         # unredacted
05_Experiments/configs/
  traffic_config*.yaml                  # public: captures + verification status, no MACs
  private/device_macs.yaml              # git-ignored: capture -> MAC
```

Suggested `.gitignore` additions (not applied): `07_Documentation/validation/private/`,
`*.bindings_cache.json`, `05_Experiments/configs/private/`, `*.joblib`, and a decision on
`01_Literature/Research_Papers/`.

## 7. Files requiring further review

1. `07_Documentation/validation/mac_verification.json`: agreement decision on publishing
   per-device MAC/IP mappings; phone MACs must be removed regardless.
2. `07_Documentation/validation/mac_verification.bindings_cache.json`: make private / ignore.
3. `07_Documentation/validation/remote_holdout_mac_audit.md`: remove laptop hostname,
   Android vendor class, personal-host MACs and gateway MAC.
4. `05_Experiments/configs/traffic_config.yaml`: device MACs and IPs, plus one phone MAC
   in an evidence string (ecobee entries).
5. `05_Experiments/configs/traffic_config_remote_holdout.yaml`: device MACs and IPs.
6. `07_Documentation/milestone1_validation.md`: MAC verification table (15 distinct MACs,
   incl. phone MACs).
7. `07_Documentation/dataset_report.md`: 2 phone MACs in §5.
8. `01_Literature/Research_Papers/` (34 PDFs): copyright check before any public push
   (outside the PingPong agreement).

## Final checks

* Files modified or deleted: **none**. The only file created is this report.
  Verified by SHA-256 of every working-tree file outside `.git/`, `.venv/` and raw data,
  plus size/mtime of all 1,089 raw files, before and after writing it.
* Datasets or experiments regenerated: **none**. Commits created: **none** (HEAD unchanged at `df862c8`).
* Working tree: the only new entry in `git status` is this report (untracked).
