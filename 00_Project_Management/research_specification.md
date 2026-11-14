# CoT-Obfuscate Research Specification

## Working Title
CoT-Obfuscate: Context-Aware Reinforcement Learning for Privacy-Preserving IoT Traffic Fingerprint Obfuscation.

## Research Objective
Investigate whether LLM-generated contextual representations can improve reinforcement-learning-based IoT traffic fingerprint obfuscation while maintaining an acceptable privacy–utility trade-off.

## Proposed Architecture
- TinyLlama 1.1B Chat: Contextual reasoning.
- all-MiniLM-L6-v2: Contextual embedding.
- PPO: Primary reinforcement learning algorithm.
- DQN, A2C and discrete SAC: Comparison algorithms.
- Random Forest and 1D-CNN: Primary attacker candidates.
- Transformer: Optional advanced attacker.
- Python traffic replay simulator.

## Dataset Candidates
1. PingPong IoT dataset.
2. UNSW-IoTraffic.
3. Deakin IoT Traffic Dataset, subject to compatibility.

## Proposed Defence Actions
- Dummy packet injection.
- Packet padding.
- Timing jitter.

## Research Questions
RQ1: Does contextual information improve traffic obfuscation compared with traffic-feature-only RL?

RQ2: How does PPO compare with alternative RL algorithms?

RQ3: What computational overhead is introduced by contextual reasoning?

RQ4: How robust is the defence against attackers retrained on obfuscated traffic?

## Proposed Contributions
1. Context-augmented RL architecture for IoT traffic obfuscation.
2. Validated LLM contextual representation pipeline.
3. Comparative evaluation of RL algorithms.
4. Privacy–utility and adaptive-attacker evaluation.

## Research Integrity
All contributions, novelty claims and performance improvements remain subject to literature verification and experimental validation.

## Publication Target
Q2 journal preferred, with Q3 as an alternative depending on research quality and journal fit.