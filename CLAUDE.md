# CoT-Obfuscate — Project Instructions

## 1. Research Objective

Develop and experimentally evaluate a context-aware reinforcement learning framework for privacy-preserving IoT traffic fingerprint obfuscation.

## 2. Proposed Architecture

- LLM: TinyLlama 1.1B Chat
- Quantization: GGUF Q4_K_M initially
- Context encoder: all-MiniLM-L6-v2
- Primary RL algorithm: PPO
- RL comparisons: DQN, A2C and discrete SAC
- Attackers: Random Forest, 1D-CNN and optional Transformer
- Obfuscation: Dummy packet injection, packet padding and timing jitter
- Environment: Python traffic replay simulator

These are provisional research decisions and must be validated before implementation.

## 3. Dataset Candidates

- PingPong IoT dataset
- UNSW-IoTraffic dataset
- Deakin IoT Traffic Dataset, if compatible

Never fabricate missing event labels or dataset properties.

## 4. Implementation Rules

1. Inspect existing files before modifying them.
2. Never overwrite user files without approval.
3. Preserve raw datasets.
4. Prevent train/test data leakage.
5. Use reproducible data splits and random seeds.
6. Write tests for major components.
7. Save experiment configurations and logs.
8. Never claim an experiment passed unless it was executed.
9. Do not silently change approved research decisions.
10. Report implementation limitations.

## 5. Research Integrity

- No fabricated citations.
- No fabricated results.
- No unsupported novelty claims.
- No unimplemented differential privacy guarantees.
- No claims of physical deployment based only on simulation.

## 6. Documentation

Maintain:
- dataset_report.md
- implementation_log.md
- experiment_log.md
- reproducibility documentation

## 7. Development Workflow

For each milestone:

1. Inspect requirements.
2. Propose an implementation plan.
3. Wait for approval.
4. Implement incrementally.
5. Run tests.
6. Report actual results.
7. Update documentation.

Prioritize scientific correctness and reproducibility over implementation speed.
