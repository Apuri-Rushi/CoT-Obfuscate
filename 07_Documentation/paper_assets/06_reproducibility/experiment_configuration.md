# Experiment configuration (reference only; configs are NOT copied, and must not be edited)

All configs live in `05_Experiments/configs/`. The SHA-256 prefixes below were recorded on 2026-11-29. Pre-registered runs also store their own config hash in their run metadata.

| Config | SHA-256 (prefix) | Experiment / run(s) | Seeds |
|---|---|---|---|
| `traffic_config.yaml` | 8d5dc5477a1b42b4 | M1 data build (within-session) | — |
| `traffic_config_remote_holdout.yaml` | a65a5542b64e1e76 | M1 data build (remote) | — |
| `rf_baseline.yaml` | 9e6abe71242c2426 | M1 `20261118_m1_rf`; proxy RF; ARF attackers | RF 42 |
| `cnn_baseline.yaml` | 9638eca767fac928 | M2 `20261119_m2_cnn` | 42–46 |
| `obfuscation_eval.yaml` | fd113dc15e1c6b6f | M3 `20261126_m3_obf` | transform seed per config |
| `adaptive_eval.yaml` | 60f1f449ad272f56 | M4 `20261126_m4_adaptive`, `_actsel` | T: 1101–1105; M: 42–46 |
| `ppo_shaping.yaml`, `ppo_gate3.yaml`, `ppo_gate3_revalidation.yaml` | 8bad3070…, 08437aad…, 4847c484… | M5 Gate 3 | see the `seeds:` / `proxy.seed` entries in the config (proxy seed 42) |
| `ppo_pilot.yaml`, `ppo_extension.yaml` | 04ff53d2…, 330e65c4… | M5 `20261127_m5_pilot`, `_ext` | PPO 42 |
| `llm_context.yaml` | babd2649831fcf6b | M6 `20261127_m6_ctx` (+ model pins) | PPO 42 |
| `cc_ppo.yaml` | 730f15d546295e63 | CC `20261127_cc_stage0` … `stage3` | PPO 42–44; validation episodes 20261128; policy sampling 3401; refit 3501 / 3601 |
| `llm_cc_ppo_v2.yaml` (+ `llm_cc_ppo_v2/` labels and benchmark) | 61c0dfc58fb659d1 | v2 `20261129_v2_ctx` | generation seeds 0–14; development seeds 100–102 |
| `cc_adaptive_rf.yaml` | 1d100024dffb5ce8 | ARF `20261129_arf_full` (smoke `_smoke`) | sessions 3701; sampling 3801; RF 42 |

## Pre-registrations (frozen before their confirmatory runs)

| Document | Frozen before |
|---|---|
| `07_Documentation/cc_ppo_preregistration.md` (SHA-256 884fb6be…) | CC training |
| `07_Documentation/llm_cc_ppo_v2_preregistration.md` (Part A) | v2 generation |
| `07_Documentation/cc_adaptive_rf_preregistration.md` (SHA-256 af5c4712…) | ARF full run |
