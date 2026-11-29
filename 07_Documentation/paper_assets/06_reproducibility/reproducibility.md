# Reproducibility

## Environment

* Python **3.10.11** (Windows launcher: `py -3.10`)
* Project virtual environment in `.venv/` (git-ignored)

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

## Data

Raw data lives in `02_Datasets/raw/` and is never modified by code (read-only opens;
verified by size/mtime snapshot before and after the pipeline run). Raw and processed data
are git-ignored. The SHA-256 of every raw file a run reads is written to that run's
`manifest.json`; compare against it to confirm you have identical inputs.

## Running

```powershell
# list every capture the loader can find
.venv\Scripts\python.exe 04_Implementation\run_traffic_pipeline.py --inventory

# build processed windows (refuses to overwrite a non-empty output dir)
.venv\Scripts\python.exe 04_Implementation\run_traffic_pipeline.py --config 05_Experiments\configs\traffic_config.yaml
#   add --overwrite to replace 02_Datasets\processed\pingpong_m1

# tests
.venv\Scripts\python.exe -m pytest -v
.venv\Scripts\python.exe -m pytest -v -m "not real_data"   # without the raw dataset
```

## Frozen Milestone 1 build and Random Forest baseline

```powershell
.venv\Scripts\python.exe 04_Implementation\run_traffic_pipeline.py --config 05_Experiments\configs\traffic_config.yaml --overwrite
.venv\Scripts\python.exe 04_Implementation\run_traffic_pipeline.py --config 05_Experiments\configs\traffic_config_remote_holdout.yaml --overwrite
.venv\Scripts\python.exe 04_Implementation\validation\check_processed_dataset.py 02_Datasets\processed\pingpong_m1
.venv\Scripts\python.exe 04_Implementation\run_rf_baseline.py --mode within_session --run-id <id>
.venv\Scripts\python.exe 04_Implementation\run_rf_baseline.py --mode remote_holdout --run-id <id>
```

The RF uses `random_state = seed` from `rf_baseline.yaml`; same seed and same processed data
give identical models and predictions (`test_same_seed_same_model_and_predictions`). The
result JSON stores the SHA-256 of the `windows.npz` it was trained on.

## 1D-CNN attacker (Milestone 2)

```powershell
# CPU-only PyTorch (pinned in requirements.txt)
.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe 04_Implementation\run_cnn_baseline.py --mode within_session --run-id <id>
.venv\Scripts\python.exe 04_Implementation\run_cnn_baseline.py --mode remote_holdout --run-id <id>
```

Seeds 42–46 (`cnn_baseline.yaml`). Each run sets Python/NumPy/torch seeds, a single torch thread
and `torch.use_deterministic_algorithms(True)`. Same seed, data, torch version and thread count
give identical weights (`test_same_seed_is_deterministic`). Results can differ across torch
versions or thread counts; both are recorded in every result file.

## Validation scripts (Milestone 1)

```powershell
# official evidence: download as text, do not execute (record the commit you used)
curl -o execute_signature_generation.sh https://raw.githubusercontent.com/uci-plrg/pingpong/f3430ec011f8402654866dcf32552c6713ec953d/Code/Projects/PacketLevelSignatureExtractor/execute_signature_generation.sh
#   expected SHA-256: ff3f56cb7c8ba6738ae39eb3afc778c7b46963c5330da33bb55ad5b38ff32fe5
.venv\Scripts\python.exe 04_Implementation\validation\verify_device_macs.py execute_signature_generation.sh --official-commit f3430ec011f8402654866dcf32552c6713ec953d
.venv\Scripts\python.exe 04_Implementation\validation\make_public_mac_summary.py
.venv\Scripts\python.exe 04_Implementation\validation\window_sensitivity.py
.venv\Scripts\python.exe 04_Implementation\validation\packet_size_report.py
```

Aggregate outputs go to `07_Documentation/validation/`. The full MAC evidence
(`mac_verification.json`) and its IP→MAC cache (`mac_verification.bindings_cache.json`;
delete it to force a full re-scan) go to the git-ignored `07_Documentation/validation/private/`.
`make_public_mac_summary.py` derives the public, redacted `mac_verification_summary.json`.

## Private device mapping (required to run the pipeline)

The public configs `traffic_config.yaml` and `traffic_config_remote_holdout.yaml` contain no
MAC or IP values. They name a private file via `private_mappings:`
(`05_Experiments/configs/private/device_mappings.yaml`, git-ignored under the PingPong
data-sharing agreement):

```yaml
mappings:
  evaluation-datasets/<scenario>/standalone/<device>/.../<capture>.pcap:
    device_mac: "<device MAC>"
    mac_official_evidence: "<official DEVICE_IP and script line>"
```

`load_config` merges it into the capture list and raises `PrivateMappingError` (no fallback,
no substitution) if:
* the `private_mappings` pointer is missing, or resolves outside `05_Experiments/configs/private/`;
* the file is missing, is a bootstrap draft, has duplicate keys, or has a malformed structure;
* a capture has no entry, an entry lacks `device_mac` / `mac_official_evidence`, or a MAC is
  invalid. Quote MACs: unquoted digit-only MACs are parsed by YAML as numbers;
* a public config contains private fields, lists a capture twice, or its
  `mac_official_evidence_public` differs from the redaction of the private evidence.

### Recreating the private mapping on a fresh checkout (bootstrap)

The normal verification needs the accepted mapping, so a fresh checkout starts with the
bootstrap mode, which reads only the public configs:

```powershell
.venv\Scripts\python.exe 04_Implementation\validation\verify_device_macs.py execute_signature_generation.sh `
    --bootstrap --official-commit f3430ec011f8402654866dcf32552c6713ec953d
# -> 05_Experiments/configs/private/device_mappings.draft.yaml   (private, git-ignored)
```

Status vocabulary:

| Stage | Who | Meaning |
|---|---|---|
| `candidate_same_capture` / `candidate_other_capture` | bootstrap | MAC bound (share 1.0, single MAC) to the official device-side IP in the capture itself / in other captures of the same device |
| `no_candidate` | bootstrap | no device-side evidence, conflicting MACs or share < 1.0, so nothing is proposed |
| `verified_same_capture` / `verified_other_capture` | normal verification | the mapping's MAC matches the official evidence |
| accepted (`mac_verified: true`) | project owner only | set in the public config after review |

The draft is marked `draft: true` and the pipeline refuses to load it. Each candidate has:

| Field | Meaning |
|---|---|
| `device_mac` | MAC bound to the official device-side IP (single MAC, share 1.0) |
| `mac_official_evidence` | private evidence text reconstructed from the public config's `mac_official_evidence_public`, with each `<IP>` filled with the official `DEVICE_IP` of the script line it cites. Its redaction equals the public text |
| `public_evidence_match` | `true` if that reconstruction succeeded and cites at least one line the candidate rests on |
| `bootstrap_evidence` | the bootstrap's own row-by-row evidence (for the reviewer only) |
| `candidate_status`, `binding_frames`, `binding_share`, `review_status: pending_manual_review` | review information. **Never copied** |

### Promoting a candidate (manual, one entry at a time)

1. **Review.** Check that the script lines cited in `mac_official_evidence` and
   `bootstrap_evidence` are device side in the pinned official script, that `binding_share`
   is 1.0, and, for `candidate_other_capture`, that the capture is the same physical
   device. Skip any candidate you cannot confirm.
2. **Copy exactly two fields**, verbatim, under the same pcap key in
   `05_Experiments/configs/private/device_mappings.yaml` (create the file with a top-level
   `mappings:` key; never add `draft: true`):
   ```yaml
   mappings:
     <same pcap path as in the draft>:
       device_mac: "<copied, quoted>"
       mac_official_evidence: "<copied verbatim>"
   ```
   If `public_evidence_match` is `false`, write `mac_official_evidence` by hand so that its
   redaction (MACs → `<MAC>`, IPs → `<IP>`) equals the capture's
   `mac_official_evidence_public`. Otherwise the loader rejects it.
3. **Load and verify.** `load_config` now accepts only promoted entries whose evidence matches
   the public config. Run the normal verification (step above) and
   `make_public_mac_summary.py`, and confirm the regenerated summary is identical to the
   committed `validation/mac_verification_summary.json` (20 accepted, 3 unverified).
4. **Acceptance** (`mac_verified: true` in the public configs) is a project-owner decision.
   Bootstrap and promotion never change it, and never edit the public configs.

Expected bootstrap outcome on this release (checked 2026-11-18):
* 19 of the 20 accepted mappings are reproduced as candidates with the same MAC (16
  same-capture, 3 other-capture). For all 19, `public_evidence_match: true`, and copying the
  two fields passes the loader's public/private evidence check. 17 evidence strings are
  byte-identical to the original private file; 2 write a full IP where the original used a
  short last-octet form. Both redact to the same public text.
* **wemo-insight-plug** is `no_candidate`, because its other-capture rows conflict: the
  public-dataset row at official line 1045 uses a non-device IP format (see
  `milestone1_validation.md` §1). Resolve it manually from the IFTTT row (line 855):
  confirm the binding, write its `device_mac` and evidence (redacting to the public text) by
  hand. The bootstrap deliberately does not choose between conflicting official rows.
* The 3 unverified captures (ecobee fan/hvac, nest) are `no_candidate` and are not promoted.

### Output-path rules

* Normal verification `--out`: a `.json` file inside `07_Documentation/validation/private/`
  (git-ignored). The accepted mapping, drafts, bindings caches and other file types are
  refused. The bindings cache is written next to it.
* Bootstrap `--draft-out`: a `*.draft.yaml` file inside `05_Experiments/configs/private/`.
  `device_mappings.yaml`, `mac_verification.json`, `mac_verification.bindings_cache.json` and
  `remote_holdout_mac_audit.md` are always refused. `--overwrite` replaces only an existing
  file that is itself a draft (`draft: true`).
* All paths are validated before any pcap, cache or private mapping is read or written.
  Console output never shows MAC/IP values.

## Determinism

The traffic pipeline uses no random numbers: discovery is sorted, splits are by event
order, and features are closed-form. Two runs with the same config and inputs produce
identical arrays (covered by `test_write_outputs_reproducible_and_raw_untouched`).
`seed` in the config is recorded for downstream randomised components.

## Loading processed data

```python
import sys; sys.path.insert(0, "04_Implementation")
from traffic.preprocessing import load_processed
d = load_processed("02_Datasets/processed/pingpong_m1")   # adds *_std arrays (train-fit scalers)
```

Keys: `summary_X` (n×39), `sequence_X` (n×100×3), `sequence_mask`, `split`, `device`,
`event_type`, `kind`, `capture_id`, `scenario`, `anchor_ts`, `position`, `device_mac`,
`mac_verified`, `sequence_truncated`; feature names are in `manifest.json`.

## Obfuscation evaluation (Milestone 3, non-adaptive attackers)

```powershell
.venv\Scripts\python.exe 04_Implementation\run_obfuscation_eval.py --run-id <id>
# subsets:  --modes within_session   --conditions original jitter_high
```

Requires the frozen processed datasets, the RF run `20261118_m1_rf` and the CNN run
`20261119_m2_cnn` (paths in `05_Experiments/configs/obfuscation_eval.yaml`). The runner verifies
the SHA-256 of every checkpoint and of each `windows.npz` against the baseline result records,
and aborts unless the `original` condition reproduces the stored features and every stored
baseline test metric exactly. Randomness: one generator per (transform_seed, capture_id,
mechanism), so outputs do not depend on processing order; the same config gives identical
transformed windows (SHA-256 recorded per condition). CNN inference uses 1 torch thread and
deterministic algorithms. Outputs (git-ignored, never overwritten):
`02_Datasets/transformed/obfuscation_eval/<id>/<mode>/<condition>/windows.npz` and
`05_Experiments/results/obfuscation_eval/<id>/` (`<mode>__<condition>.json`, `summary.json`,
`summary.md`).

## Adaptive attacker evaluation (Milestone 4)

Additional dependency: matplotlib 3.10.0 and its pinned dependencies (`requirements.txt`).
Requires everything listed for Milestone 3 (processed datasets, RF run `20261118_m1_rf`, CNN run
`20261119_m2_cnn`). Config: `05_Experiments/configs/adaptive_eval.yaml` (conditions are taken from
`obfuscation_eval.yaml`; seeds, designs, activity grid and selection rule are in the file).

```powershell
# 1. activity-aware scheduler selection: transforms train + val roles only, never test
.venv\Scripts\python.exe 04_Implementation\run_activity_selection.py --run-id <sel_id>

# 2. final evaluation (Designs T and M); the two protocols can run in separate processes
.venv\Scripts\python.exe 04_Implementation\run_adaptive_eval.py --run-id <id> --modes within_session --conditions original pad_uniform_medium pad_block_medium jitter_medium dummy_low dummy_medium dummy_high combined_medium_uniform combined_medium_block
.venv\Scripts\python.exe 04_Implementation\run_adaptive_eval.py --run-id <id> --modes remote_holdout --resume --conditions <same list>
#    activity conditions only if selection.json names a selected setting:
#    ... --resume --selection 05_Experiments\results\adaptive_obfuscation\<sel_id>\selection.json --conditions dummy_activity combined_activity

# 3. aggregation, statistics and plots (no training; refuses to overwrite summary.json)
.venv\Scripts\python.exe 04_Implementation\make_adaptive_report.py --run-id <id> --selection 05_Experiments\results\adaptive_obfuscation\<sel_id>\selection.json
```

* Randomness: transformation generators are keyed `(transform_seed, role, capture_id, mechanism)`
  with roles train / val / test, so each role's noise is independent of the others and of the
  processing order. Model seeds set Python / NumPy / torch seeds; CNN training uses 1 thread and
  deterministic algorithms. Re-running a cell gives identical metrics.
* `--resume` skips cells whose JSON file already exists; nothing is ever overwritten. Each
  invocation writes its own `run_meta__<modes>__<timestamp>.json` (git commit, dirty flag, config
  SHA-256, selection SHA-256 when given).
* Outputs (git-ignored): `05_Experiments/results/adaptive_obfuscation/<id>/` and CNN checkpoints
  in `05_Experiments/checkpoints/adaptive_obfuscation/<id>/`; transformed windows and RF models are
  not stored (regenerable; array digests recorded per role).
* Runtime of run `20261126_m4_adaptive` (Windows, 12 logical CPUs, CPU-only torch, the two
  protocols in parallel processes, partly concurrent with the selection run): wall-clock ≈ 8.6 h
  (within-session) and ≈ 6.7 h (remote-holdout), both including an apparent ≈ 4.7 h machine
  suspension. Selection run: per-candidate times sum to ≈ 1.4 h.

## LLM context pipeline (Milestone 6, D49)

Install the pinned packages without upgrading anything (see `requirements.txt`; the llama.cpp wheel must be the
0.3.2 CPU build on AVX2-only CPUs). Download the models at the pinned revisions into the git-ignored folders:

```
python -c "from huggingface_hub import hf_hub_download; hf_hub_download('TheBloke/TinyLlama-1.1B-Chat-v1.0-GGUF', 'tinyllama-1.1b-chat-v1.0.Q4_K_M.gguf', revision='52e7645ba7c309695bec7ac98f4f005b139cf465', local_dir='03_Models/TinyLlama')"
python -c "from huggingface_hub import snapshot_download; snapshot_download('sentence-transformers/all-MiniLM-L6-v2', revision='1110a243fdf4706b3f48f1d95db1a4f5529b4d41', local_dir='03_Models/SentenceBERT/all-MiniLM-L6-v2')"
```

The generator verifies the GGUF SHA-256 recorded in `05_Experiments/configs/llm_context.yaml`.

```
# real TinyLlama + MiniLM inference -> 05_Experiments/results/llm_context/<id>/context.json
.venv\Scripts\python.exe 04_Implementation\build_context_embeddings.py --run-id <context id>
# 4-condition experiment (training blocks + validation blocks only; needs the Gate 4 pilot run 20261127_m5_pilot
# for its training-only normaliser and round-0 proxy)
.venv\Scripts\python.exe 04_Implementation\run_context_experiment.py --run-id <id> --context-run <context id>
# tests (the real_model test is skipped if the model files are absent)
.venv\Scripts\python.exe -m pytest tests\test_context_pipeline.py
```

Generation is greedy with the llama.cpp state reset before every call (required for identical outputs).
Runs used: context `20261127_m6_context`, experiment `20261127_m6_ctx` (smoke: `20261127_m6_ctx_smoke`).

## CC-PPO (D50)

Requires sb3-contrib 2.8.0 (pinned in `requirements.txt`), the M6 model files, and the Gate 4 pilot run `20261127_m5_pilot` (its training-only normaliser and round-0 proxy P₀).

**Uses training and validation blocks only; never test data.** The pre-registration is `07_Documentation/cc_ppo_preregistration.md`.

```
.venv\Scripts\python.exe 04_Implementation\stage0_cc_rewards.py ...      # Stage 0 calibration -> 20261127_cc_stage0
.venv\Scripts\python.exe 04_Implementation\build_cc_context.py ...       # TinyLlama/MiniLM context (cc_context_v2.json)
.venv\Scripts\python.exe 04_Implementation\run_cc_experiment.py --run-id <id> --stage0 20261127_cc_stage0 --configs P2 P3 P4 P5 P5s --seeds 42 43 44 --parallel 4 --include-p1
.venv\Scripts\python.exe 04_Implementation\stage3_cc_refit.py --run-id <id3> --stage0 20261127_cc_stage0 --source-run <id> --seeds 42 43 44
.venv\Scripts\python.exe 04_Implementation\analyse_cc.py --runs <id> --stage 2 --refit-run <id3>
.venv\Scripts\python.exe 04_Implementation\make_cc_figures.py --run <id>
.venv\Scripts\python.exe -m pytest tests\test_cc_safety.py tests\test_cc_analysis.py
```

**Seeds:**
- PPO seeds: 42, 43, 44.
- Validation: episode seed 20261128; policy-sampling seed 3401, keyed per segment and profile.
- Stage 3: profile draw seeds 3501 + block; sampling seeds 3601 + PPO seed.

**Reproducibility checks:**
- Retraining is reproducible (`20261127_cc_smoke2`).
- Profile-split evaluation is byte-identical to unsplit evaluation.

**Integrity checks in run metadata:** each run records the git commit (dirty working tree), the config SHA-256 and the pre-registration SHA-256.

**Runtime:** about 2.1 h training (4 parallel workers, CPU) plus 2.1 h evaluation for Stage 2; 45 min for Stage 3.

Runs: `20261127_cc_stage0`, `_stage1`, `_stage2`, `_stage3`.

## CC-PPO adaptive-RF privacy evaluation

Requires the CC Stage 0 run (`20261127_cc_stage0`), the CC Stage 2 checkpoints (`05_Experiments/checkpoints/cc_ppo/20261127_cc_stage2/`) and the Gate 4 pilot run (normaliser).

**Validation blocks only.** `load_setup` reads files that also contain test-period rows and packets; the split guard proves they are not used.

```
.venv\Scripts\python.exe 04_Implementation\run_cc_adaptive_rf.py --phase rollout --run-id <id> [--smoke] [--workers 4]
.venv\Scripts\python.exe 04_Implementation\run_cc_adaptive_rf.py --phase attack  --run-id <id>
.venv\Scripts\python.exe 04_Implementation\run_cc_adaptive_rf.py --phase analyse --run-id <id>
.venv\Scripts\python.exe 04_Implementation\make_arf_figures.py --run <id>
.venv\Scripts\python.exe -m pytest tests\test_cc_adaptive_rf.py
```

**Seeds:** session draws 3701 and action sampling 3801, keyed by (replicate, profile, split, block); RF seed 42 (`rf_baseline.yaml`).

**Resumability:** the rollout phase skips instance–profile cells already saved under `cells/`.

**Runtime:** about 26 min for rollouts (4 workers) plus about 7 min for attackers.

Run: `20261129_arf_full` (smoke: `20261129_arf_smoke`).

## Paper assets: what a fresh clone can and cannot regenerate

A public clone of the repository contains the code, configurations, pre-registrations and the committed paper assets. It does **not** contain:
- `05_Experiments/results/` (git-ignored). The aggregate analysis outputs are retained by the authors and are not in the public repository; see the manuscript section "Reproducibility and data availability".
- The PingPong dataset, which is available from its authors under their Acceptable Use Agreement.
- Processed, transformed or shaped data, trained models and checkpoints, and model weights.
- The private device mapping (`05_Experiments/configs/private/`).

### Generation scripts and their inputs

| Script (run from the repository root) | Required inputs | Writes | Fresh clone |
|---|---|---|---|
| `07_Documentation/paper_assets/07_paper_generation/generate_paper.py` (`--split`, `--check-only`, `--figure-prefix`) | Committed only: `01_manuscript/*.md` and `02_figures/final/*.png`. Python standard library | Section files in `01_manuscript/`; `07_paper_generation/build/` | **Runs** |
| `07_Documentation/paper_assets/07_paper_generation/make_paper_tables.py` | The manuscript, plus git-ignored archived results: `rf_baseline/20261118_m1_rf/*__*.json`, `cnn_baseline/20261119_m2_cnn/*__summary.json`, `adaptive_obfuscation/20261126_m4_adaptive/summary.json`, `cc_ppo/20261127_cc_stage2/analysis_stage2.json`, `cc_adaptive_rf/20261129_arf_full/{analysis,attack_results}.json`, `llm_cc_ppo_v2/20261129_v2_ctx/metrics.json` | `07_Documentation/paper_assets/03_tables/final/*`, `03_tables/source/table_check.json`, `05_evidence/statistical_results.md` | **Cannot run** (needs archived results) |
| `07_Documentation/paper_assets/07_paper_generation/make_paper_figures.py` | Git-ignored archived results: the M1, M2, M4, CC Stage 2, adaptive-RF and v2 files listed above. Drawing code (committed): `07_Documentation/paper/make_paper_figures.py`, `04_Implementation/make_cc_figures.py`, `04_Implementation/make_arf_figures.py`. Identity check against the committed `07_Documentation/paper/figures/figure_data.json` | `07_Documentation/paper_assets/02_figures/final/*`, `02_figures/previews/*`, `02_figures/source/figure_data.json` | **Cannot run** (needs archived results) |
| `07_Documentation/paper/make_paper_figures.py` (original 200-DPI snapshot) | The M1, M2, M4, adaptive-RF and v2 result files above, plus three archived plot PNGs in `cc_ppo/20261127_cc_stage2/plots/` and `cc_adaptive_rf/20261129_arf_full/plots/` | `07_Documentation/paper/figures/*` | **Cannot run** (needs archived results) |
| `04_Implementation/make_cc_figures.py`, `04_Implementation/make_arf_figures.py` (run directly) | CC Stage 2 or adaptive-RF archived results | Plots inside the archived results folder | **Cannot run** (needs archived results) |
| Experiments (M1–M6, CC-PPO, LLM-CC-PPO v2, adaptive RF; see `07_Documentation/reproducibility.md`) | The PingPong dataset (under its AUA); the private device mapping, rebuilt as described in `07_Documentation/reproducibility.md`, "Private device mapping"; processed data; model weights (TinyLlama GGUF, MiniLM); compute (CPU; PPO runs take hours) | `05_Experiments/results/` | **Cannot run** without the dataset, the mapping and compute |

All archived-result paths are relative to `05_Experiments/results/`. Paths such as `01_manuscript/`, `02_figures/`, `03_tables/` and `07_paper_generation/` are relative to `07_Documentation/paper_assets/`.

### Committed outputs (authoritative; inspect without regenerating)

| Output | What it is |
|---|---|
| `07_Documentation/paper_assets/01_manuscript/cot_obfuscate_paper.md` | The complete manuscript, byte-identical to `07_Documentation/paper/cot_obfuscate_paper.md` |
| `07_Documentation/paper_assets/02_figures/final/*.png` and `*.pdf` | The 7 final figures (PNG at 300 DPI, plus PDF). `01_manuscript/figures/` holds byte-identical PNG copies so that the manuscript's image links resolve |
| `07_Documentation/paper_assets/02_figures/source/figure_data.json` | Plotted values for Figs 2, 3 and 6. **Figs 4a, 4b and 5 have source paths only**; adding their plotted values is deferred |
| `07_Documentation/paper_assets/03_tables/final/table1–7.md` and `table1–6.csv` | The tables as in the manuscript, plus full-precision values with their source paths |
| `07_Documentation/paper_assets/03_tables/source/table_check.json` | The cell-by-cell manuscript-vs-archive check, recorded when the archived results were available |
| `07_Documentation/paper_assets/05_evidence/statistical_results.md`, `claim_to_evidence_mapping.md`, `evidence_inventory_and_claim_audit.md` | Full-precision statistics and the trace from each claim to its result file |

A reader without the archived results can inspect and cite these committed outputs, and can re-run `generate_paper.py`. They cannot regenerate the tables or figures, or re-check them against the archive.
