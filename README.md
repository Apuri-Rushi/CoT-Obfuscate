# CoT-Obfuscate

**Budget-guarded adaptive traffic obfuscation for IoT privacy: a reinforcement learning approach**

B.Tech Project (BTP) research repository. **Status: research in progress** (last updated 1 December 2026).

> **Scope of all results.** Every result comes from simulation (traffic replay) on one dataset. Nothing here has been deployed on physical devices, and no formal or differential privacy guarantee is implemented or claimed.

## Contents

1. [Overview](#1-overview)
2. [System architecture](#2-system-architecture)
3. [Research methodology](#3-research-methodology)
4. [Results](#4-results)
5. [Current status](#5-current-status)
6. [Limitations](#6-limitations)
7. [Future work](#7-future-work)
8. [Repository structure](#8-repository-structure)
9. [Setup and execution](#9-setup-and-execution)
10. [Data, documentation and citation](#10-data-documentation-and-citation)

## 1. Overview

**Problem.** Smart-home traffic is usually encrypted, but packet sizes, directions and timing still reveal which device is present. A passive observer can train a classifier on this metadata to fingerprint devices.

**Defence and cost.** Traffic can be reshaped with padding, timing jitter and dummy packets. This costs bandwidth and latency. A defence that fools a fixed (*frozen*) classifier may also fail against an *adaptive* attacker that is retrained on the reshaped traffic.

**Research question.** Can a reinforcement-learning policy, trained with Proximal Policy Optimization (PPO), choose obfuscation actions that reduce fingerprinting under a hard bandwidth budget and a latency bound? Does operator context, structured or produced by a small language model, help?

**Approach.** The project measures attacker baselines, tests fixed defences against frozen and adaptive attackers, trains PPO policies behind a safety layer, and reports negative results in full.

## 2. System architecture

```mermaid
flowchart LR
    A[PingPong IoT traffic<br/>17 captures, 13 devices] --> B[Preprocessing<br/>windows, features, time-based splits]
    B --> C[Fingerprinting attackers<br/>Random Forest, 1D-CNN]
    B --> D[Traffic replay simulator<br/>1 s decisions]
    X[Operator profile<br/>budget + preference] --> E
    D -->|28 causal features| E[PPO policy<br/>8 actions]
    E --> F[Safety layer<br/>action mask + event guard]
    F --> D
    D --> G[Shaped traffic]
    G --> H[Attacker-based evaluation<br/>frozen, adaptive, mixed RF]
    C -.-> H
    P[RF reward proxy<br/>training data only] -.->|reward| E
```

| Component | Description |
|---|---|
| **Data** | PingPong local-phone/standalone captures: 17 captures, 13 devices, 3,383 windows around device events and matched background periods |
| **Preprocessing** | Packet extraction, 39 summary features and packet sequences; each capture split in time into 60/20/20 train/validation/test with guard gaps |
| **Attackers** | Random Forest (500 trees) and 1D-CNN device classifiers |
| **Policy** | PPO; the budget-guarded version (CC-PPO) uses MaskablePPO. One decision per second, 1,800 s episodes |
| **Actions (8)** | none; padding (low, medium); jitter (low, medium); dummy packets (low, medium); combined |
| **Budget safety** | Trailing 600 s byte budget. Level 1 masks actions predicted to exceed it; level 2 refuses any event that would overspend |
| **Latency safety** | Added latency bounded at 50 ms |
| **Reward** | Reduction in a proxy classifier's confidence minus a preference-weighted traffic cost. The proxy is a separate Random Forest fitted on training data only; it is **not** the evaluation attacker |
| **Evaluation** | Attackers score the shaped traffic. Adaptive attackers are retrained on traffic shaped by the same policy |

![System architecture](07_Documentation/paper_assets/02_figures/final/fig1_architecture.png)

## 3. Research methodology

| Stage | What was studied | Record |
|---|---|---|
| M1 | Traffic pipeline and Random Forest baseline | [RF report](07_Documentation/rf_baseline_report.md) |
| M2 | 1D-CNN baseline (5 seeds) | [CNN report](07_Documentation/cnn_baseline_report.md) |
| M3 | Static (fixed) obfuscation against frozen attackers | [Experiment log](07_Documentation/experiment_log.md) |
| M4 | Static obfuscation against adaptive attackers | [M4 report](07_Documentation/milestone4_report.md) |
| M5 | PPO against an RF reward proxy | [Gate 4 report](07_Documentation/milestone5_gate4_report.md), [extension](07_Documentation/milestone5_gate4_extension_report.md) |
| M6 | LLM context for PPO (TinyLlama, MiniLM) | [M6 report](07_Documentation/milestone6_llm_context_report.md) |
| CC-PPO | Budget-guarded, context-conditioned PPO; 3 seeds, pre-registered | [Pre-registration](07_Documentation/cc_ppo_preregistration.md), [report](07_Documentation/cc_ppo_report.md) |
| LLM-CC-PPO v2 | Grounded and validated LLM context, pre-registered | [Pre-registration](07_Documentation/llm_cc_ppo_v2_preregistration.md), [results](07_Documentation/llm_cc_ppo_v2_stage12_results.md) |
| Adaptive RF | CC-PPO policies against retrained RF attackers, pre-registered | [Pre-registration](07_Documentation/cc_adaptive_rf_preregistration.md), [results](07_Documentation/cc_adaptive_rf_results.md) |
| R1 pilot | 4x longer P4 training, one seed, pre-registered | See [§4.5](#45-r1-pilot-longer-training-one-seed) |

**Main CC-PPO policies:**

| Policy | Context |
|---|---|
| P3 | None: 28 traffic and budget features |
| P4 | Structured: the same features plus a 7-value operator profile (budget level and privacy/utility preference) |
| P5 | LLM: MiniLM embeddings of TinyLlama text (P5s is its shuffled control) |

**Evaluation rules.** For the multi-seed studies, the training seed is the independent unit, not the traffic window. Intervals are 95 % Student-t confidence intervals, and secondary tests use Holm correction. M3 and M4 used the test split; from M5 onwards, experiments used training and validation data only.

## 4. Results

### 4.1 Attacker baselines (test split, unshaped traffic)

| Protocol / windows | RF macro-F1 | 1D-CNN macro-F1 (mean ± SD) |
|---|---:|---:|
| Within-session / event | 0.967 | 0.944 ± 0.015 |
| Within-session / background | 0.911 | 0.887 ± 0.006 |
| Remote-holdout / event | 1.000 | 0.935 ± 0.070 |
| Remote-holdout / background | 0.881 | 0.940 ± 0.053 |

### 4.2 Static obfuscation: frozen and adaptive attackers

With medium-rate dummy packets (within-session event windows, test split, 39 % window byte overhead):

| Attacker | Macro-F1 |
|---|---:|
| CNN, original traffic | 0.944 |
| Frozen CNN, shaped traffic | 0.466 |
| **Adaptive CNN, shaped traffic** | **0.923** |
| Adaptive RF, shaped traffic | 0.920 |

Retraining recovers most of the apparent protection, so frozen-attacker results are not a measure of privacy.

### 4.3 CC-PPO (validation, proxy reward, 3 seeds, 491,520 steps)

| Finding | Result |
|---|---|
| Safety | 0 overspend steps and 0 latency violations for every guarded policy |
| P4 − P3 return (primary) | +0.0119, CI [+0.0030, +0.0208] |
| P4 − state-free control | +0.0042, Holm-adjusted p = 0.069: not established |
| Same gain against a refitted proxy | +0.0017 [−0.0055, +0.0089]: **did not survive** |
| P4 − P3 on held-out profiles (descriptive) | −0.0024 [−0.0204, +0.0156]: no generalisation shown |
| PPO against a simple budget-aware heuristic | **No advantage established** |

The preference is part of the reward, so P4 > P3 shows that the policy can use context, not that context is a novel benefit.

### 4.4 Adaptive-RF evaluation of CC-PPO (validation, 3 seeds)

In the primary setting (event windows, generous budget, privacy-first), P4 lowered adaptive-RF macro-F1 from 0.995 to 0.945:

- **Change:** −0.0498, CI [−0.0642, −0.0354], at 89.4 B/s added traffic (38 % session byte overhead).
- **Narrow effect:** 31 of the 34 errors in this setting are confusion between two plugs of the same vendor.
- **Not established after Holm correction:** P4 against P3, P5 or the heuristic; background windows; the mixed RF attacker; the other two profiles.

These intervals cover policy seeds only; the attacker seed was fixed.

### 4.5 R1 pilot: longer training (one seed)

With 8 actions, an entropy of ln 8 = 2.08 nats means uniform action choice. The archived P4 policies (seeds 42–44) still ended at 1.65–1.75 nats, so a pre-registered pilot trained P4 (seed 42) four times longer with nothing else changed.

| | Archived P4 (seed 42) | R1 pilot (seed 42) |
|---|---:|---:|
| Training steps | 491,520 | 1,966,080 |
| Final policy entropy (nats) | 1.7522 | **1.2340** |
| Budget overspend steps | 0 | 0 |
| Latency violations | 0 | 0 |

**Validation return, pilot minus archived (7 training profiles): +0.0302 [+0.0251, +0.0354].**

> **How to read this.** This is a **one-seed validation result measured with the proxy reward**. The interval covers the 48 validation segments, not variation between training seeds, and those segments had been used in earlier stages. No attacker was retrained against the pilot policy, so this is **not evidence of improved privacy against an adaptive attacker**. It motivates a multi-seed replication and is not a confirmed finding.

### 4.6 LLM context: negative findings

- TinyLlama context did not improve PPO (M6: +0.0130 [−0.0167, +0.0428], one seed). P5 was not better than P4 in CC-PPO.
- Grounded and validated TinyLlama context identified the operator profile in 38.9 % of held-out cases. The pre-registered gate was 90 %, so **no PPO training with it was run**.
- For free-text configuration extraction, TinyLlama with the validator was correct on 1 of 36 clear statements. A keyword baseline was correct on 16 of 36.

These findings concern TinyLlama 1.1B in this design only.

## 5. Current status

| Work | Status |
|---|---|
| M1–M6, CC-PPO, LLM-CC-PPO v2, adaptive-RF evaluation | **Completed** (validation only from M5 onwards) |
| Manuscript draft and paper assets | **Prepared**; not submitted or published, and the R1 pilot is not included |
| R1 baseline extension and one-seed pilot | **Completed** (pre-registered gate passed) |
| Full R1 replication (P3 and P4, seeds 42–44, 1,966,080 steps) | **In preparation**: pre-registration, configuration and analysis code drafted. Runs **not authorised and not started** |
| R2 (dense training reward), R3 (adversarial proxy refitting) | Not approved, not started |
| Qwen integration | Not started |
| BERT-style packet-sequence attacker | Deferred, not started |
| Test-split evaluation of RL policies | Deferred, not started |
| Adaptive CNN or sequence attacker against PPO traffic | Not performed |

The R1 records (pre-registrations, configurations, analysis code and the R1 entries of the logs) are not part of this public repository yet, so the figures in §4.5 cannot be checked from a clone.

## 6. Limitations

- **One dataset and simulation only**, with a passive observer and no physical deployment.
- **Small seed counts:** three PPO seeds in CC-PPO; one seed in M5, M6 and the R1 pilot.
- **Proxy reward is not privacy.** Policies can exploit the reward proxy, and the CC-PPO gain did not survive a proxy refit.
- **Validation data were reused** across CC-PPO studies. RL policies have no independent test-set confirmation.
- **Narrow attacker effect:** the adaptive-RF reduction is mainly confusion between two same-vendor plugs.

More detail: [manuscript](07_Documentation/paper/cot_obfuscate_paper.md), §9.

## 7. Future work

Planned or proposed; each step needs separate approval before it starts:

1. **Multi-seed RL validation** (full R1): test whether the pilot's gain repeats and compare P4 with P3 at equal training length.
2. **Adaptive-attacker evaluation** of any improved policy, before any privacy claim.
3. **Qwen-based structured configuration extraction:** test whether a small instruction model can turn operator text into a validated configuration.
4. **BERT-style packet-sequence attacker** as a stronger evaluation model.
5. **Final privacy-versus-overhead evaluation**, including the test split, once the policies are fixed.

## 8. Repository structure

```text
00_Project_Management/   Research specification, decisions and progress tracker
04_Implementation/
  traffic/               PCAP loading, features, preprocessing, replay
  attackers/             Random Forest and 1D-CNN attackers
  obfuscation/           Padding, jitter and dummy mechanisms
  rl/                    Environment, actions, reward, proxy, safety layer
  context/               Structured and LLM operator context, validator
  evaluation/            Metrics and attacker evaluation
  validation/            Dataset and device-mapping checks
  run_*.py, analyse_*.py Experiment and analysis entry points
05_Experiments/configs/  Experiment configurations (YAML)
07_Documentation/        Reports, pre-registrations, logs, reproducibility guide
  paper/, paper_assets/  Manuscript, figures, tables, evidence records
tests/                   Unit and integration tests
requirements.txt         Pinned dependencies
```

Datasets, model weights, checkpoints, results and the private device mapping are deliberately not in the repository.

## 9. Setup and execution

**Environment.** Developed and run on Windows with Python 3.10.11, CPU only. From the repository root (PowerShell):

```powershell
py -3.10 -m venv .venv
.venv\Scripts\python.exe -m pip install torch==2.5.1 --index-url https://download.pytorch.org/whl/cpu
.venv\Scripts\python.exe -m pip install llama-cpp-python==0.3.2 --only-binary=:all: --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

`llama-cpp-python` is needed only for the LLM context experiments.

**Tests** (tests marked `real_data` or `real_model` need files that are not in the repository):

```powershell
.venv\Scripts\python.exe -m pytest -v -m "not real_data and not real_model"
```

**Experiments.** These need the PingPong dataset, a private device mapping and the outputs of earlier stages. The exact order, prerequisites, seeds and model downloads are in the [reproducibility guide](07_Documentation/reproducibility.md). Main entry points:

```powershell
# Traffic pipeline and attacker baselines
.venv\Scripts\python.exe 04_Implementation\run_traffic_pipeline.py --config 05_Experiments\configs\traffic_config.yaml
.venv\Scripts\python.exe 04_Implementation\run_rf_baseline.py --mode within_session --run-id <id>
.venv\Scripts\python.exe 04_Implementation\run_cnn_baseline.py --mode within_session --run-id <id>

# Static obfuscation against frozen attackers
.venv\Scripts\python.exe 04_Implementation\run_obfuscation_eval.py --run-id <id>

# CC-PPO training and validation (needs a completed Stage 0 run)
.venv\Scripts\python.exe 04_Implementation\run_cc_experiment.py --run-id <id> --stage0 <stage0 id> --configs P3 P4 --seeds 42 43 44 --parallel 4

# Adaptive-RF evaluation of CC-PPO: run the three phases in order
.venv\Scripts\python.exe 04_Implementation\run_cc_adaptive_rf.py --phase rollout --run-id <id>
.venv\Scripts\python.exe 04_Implementation\run_cc_adaptive_rf.py --phase attack --run-id <id>
.venv\Scripts\python.exe 04_Implementation\run_cc_adaptive_rf.py --phase analyse --run-id <id>
```

A fresh clone can inspect all committed code, reports and figures, but cannot rerun the experiments without the dataset and the files listed above.

## 10. Data, documentation and citation

**Dataset.** [PingPong](https://athinagroup.eng.uci.edu/projects/pingpong/data) is available from its authors on request, under an Acceptable Use Agreement for non-profit research and education. It is not redistributed here. Publications using it must cite:

> R. Trimananda, J. Varmarken, A. Markopoulou, B. Demsky, "Packet-Level Signatures for Smart Home Devices," NDSS 2020, doi:[10.14722/ndss.2020.24097](https://doi.org/10.14722/ndss.2020.24097).

**Key documents:**

| Document | Purpose |
|---|---|
| [Manuscript](07_Documentation/paper/cot_obfuscate_paper.md) | Full methodology and results up to the adaptive-RF study |
| [Evidence inventory](07_Documentation/paper/evidence_inventory_and_claim_audit.md) | Source of each reported number |
| [Dataset report](07_Documentation/dataset_report.md) | Dataset properties and restrictions |
| [Experiment log](07_Documentation/experiment_log.md) | Executed runs and outcomes |
| [Implementation log](07_Documentation/implementation_log.md) | Implementation history |
| [Reproducibility guide](07_Documentation/reproducibility.md) | Environment, commands, seeds and data handling |
| [Paper assets](07_Documentation/paper_assets/README.md) | Figures, tables and paper generation |

**Research integrity.** The main confirmatory experiments were pre-registered. Failed gates and negative results are reported, and proxy-reward gains are kept separate from measured attacker performance.

**Licence.** No licence file is provided at present.
